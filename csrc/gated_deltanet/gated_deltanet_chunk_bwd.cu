/*
 * Chunked Gated DeltaNet backward kernels (pure CUDA, zero Torch headers).
 *
 * Mirrors the FLA gated delta rule backward stage composition:
 *   bwd_dv_local  intra-chunk gradient wrt v_new
 *   bwd_dhu       reverse chunk recurrence carrying dh and packing dv_new
 *   bwd_dqkwg     dq/dk/dw and the gate gradient partials
 *   wy_bwd        WY-transform gradients (dk, dv, dbeta, dg)
 *   bwd_prep      L2 normalization + layout transpose back to the raw inputs
 *   bwd_gates     reverse chunk cumsum + gate transpose
 *
 * All activations are bf16 head-major [B, H, T, 128], gates fp32 [B, H, T],
 * and the incoming output gradient is token-major [B, T, H, 128].
 */

#include <api/native/gated_deltanet.h>
#include "gdn_mma.cuh"
#include "gdn_chunk_view.cuh"

#include <utils/launch.cuh>

namespace astrai::gdn {
namespace {

constexpr int kDim = kHeadDim;
constexpr int kThreads = 128;

__device__ __forceinline__ float reduce_row(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float reduce_gid(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

template <bool TransposedB>
__device__ __forceinline__ void gemm_64x64x64(float acc[8][4],
                                              const bf16* a,
                                              int lda,
                                              const bf16* b,
                                              int ldb,
                                              int row,
                                              int lane) {
#pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        unsigned af[4];
        ld_a(af, a, lda, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            unsigned bf[2];
            if constexpr (TransposedB)
                ld_bt(bf, b, ldb, n * 8, ks, lane);
            else
                ld_b_row(bf, b, ldb, ks, n * 8, lane);
            mma_acc(acc[n], af, bf);
        }
    }
}

__device__ __forceinline__ void zero_frags(float f[8][4]) {
#pragma unroll
    for (int n = 0; n < 8; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.0f;
}

__device__ __forceinline__ void transpose_shared(bf16* dst,
                                                 const bf16* src,
                                                 int tid,
                                                 int n_elems = 64 * 64) {
    for (int idx = tid; idx < n_elems; idx += kThreads) {
        const int r = idx >> 6;
        const int c = idx & 63;
        dst[c * kStrideV + r] = src[r * kStrideV + c];
    }
}

// ---------------------------------------------------------------- dv_local

constexpr int kDvLocalSharedBytes =
    2 * kChunk * kStride128 * static_cast<int>(sizeof(bf16)) +
    kChunk * kStride128 * static_cast<int>(sizeof(bf16)) +
    kChunk * kStride64 * static_cast<int>(sizeof(bf16)) +
    kChunk * static_cast<int>(sizeof(float));

template <bool Packed>
__global__ void __launch_bounds__(kThreads) bwd_dv_local_kernel(const bf16* __restrict__ q,
                                                                const bf16* __restrict__ k,
                                                                const float* __restrict__ g,
                                                                const bf16* __restrict__ do_tm,
                                                                bf16* __restrict__ dv,
                                                                float scale,
                                                                int heads,
                                                                int seq,
                                                                const int* __restrict__ chunk_token,
                                                                const int* __restrict__ chunk_rows,
                                                                int nt) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const ChunkView view = load_chunk_view<Packed>(c, chunk_token, chunk_rows);
    const int rows = Packed ? view.rows : kChunk;
    if (rows == 0) return;
    const int hh = bh % heads;
    const int b = bh / heads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int64_t token0 = (int64_t)bh * seq + view.token0;

    extern __shared__ __align__(16) char smem_raw[];
    bf16* sK = reinterpret_cast<bf16*>(smem_raw);
    bf16* sQ = sK + kChunk * kStride128;
    bf16* sA = sQ + kChunk * kStride128;
    bf16* sDo = sA + kChunk * kStride64;
    float* sG = reinterpret_cast<float*>(sDo + kChunk * kStride128);

    const bf16* k_chunk = k + token0 * kDim;
    const bf16* q_chunk = q + token0 * kDim;
    for (int i = tid; i < kChunk * (kDim / 8); i += kThreads) {
        const int row = i / (kDim / 8);
        const int col = (i % (kDim / 8)) * 8;
        uint4 kp = make_uint4(0u, 0u, 0u, 0u), qp = make_uint4(0u, 0u, 0u, 0u);
        if (row < rows) {
            kp = *reinterpret_cast<const uint4*>(k_chunk + row * kDim + col);
            qp = *reinterpret_cast<const uint4*>(q_chunk + row * kDim + col);
        }
        *reinterpret_cast<uint4*>(sK + row * kStride128 + col) = kp;
        *reinterpret_cast<uint4*>(sQ + row * kStride128 + col) = qp;
    }
    if (tid < kChunk) sG[tid] = load_gate_value(g, token0, tid, rows);
    __syncthreads();

    const int row = warp * 16;
    float acc[8][4];
    zero_frags(acc);
    for (int ks = 0; ks < kDim; ks += 16) {
        unsigned af[4];
        ld_a(af, sK, kStride128, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            unsigned bf[2];
            ld_bt(bf, sQ, kStride128, n * 8, ks, lane);
            mma_acc(acc[n], af, bf);
        }
    }
    const int r0 = row + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = n * 8 + 2 * t4;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int l = col + e;
            const float v0 = r0 <= l ? acc[n][e] * __expf(sG[l] - sG[r0]) * scale : 0.0f;
            const float v1 = r1 <= l ? acc[n][2 + e] * __expf(sG[l] - sG[r1]) * scale : 0.0f;
            sA[r0 * kStride64 + l] = to_bf16(v0);
            sA[r1 * kStride64 + l] = to_bf16(v1);
        }
    }
    for (int idx = tid; idx < kChunk * kDim; idx += kThreads) {
        const int rr = idx >> 7;
        const int col = idx & 127;
        sDo[rr * kStride128 + col] =
            rr < rows
                ? do_tm[(((int64_t)b * seq + view.token0 + rr) * heads + hh) * kDim + col]
                : to_bf16(0.0f);
    }
    __syncthreads();

    float out[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) out[n][0] = out[n][1] = out[n][2] = out[n][3] = 0.0f;
    for (int ks = 0; ks < kChunk; ks += 16) {
        unsigned af[4];
        ld_a(af, sA, kStride64, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            unsigned bf[2];
            ld_b_row(bf, sDo, kStride128, ks, n * 8, lane);
            mma_acc(out[n], af, bf);
        }
    }
    bf16* dv_chunk = dv + token0 * kDim;
#pragma unroll
    for (int n = 0; n < 16; ++n)
        st_c_bf16_rows(out[n], dv_chunk, kDim, row, n * 8, lane, rows);
}

// ---------------------------------------------------------------- dhu

template <int BV>
constexpr int dhu_shared_bytes() {
    constexpr int kSF = BV + 4;
    constexpr int kSB = BV + 8;
    return kDim * kSF * static_cast<int>(sizeof(float)) +
           kChunk * kStride128 * static_cast<int>(sizeof(bf16)) +
           kChunk * kSB * static_cast<int>(sizeof(bf16)) +
           kChunk * kSB * static_cast<int>(sizeof(bf16)) +
           2 * kChunk * static_cast<int>(sizeof(float));
}

template <int BV, bool Packed>
__global__ void __launch_bounds__(kThreads) bwd_dhu_kernel(const bf16* __restrict__ q,
                                                           const bf16* __restrict__ k,
                                                           const bf16* __restrict__ w,
                                                           const float* __restrict__ g,
                                                           const float* __restrict__ dht,
                                                           const bf16* __restrict__ do_tm,
                                                           const bf16* __restrict__ dv_local,
                                                           bf16* __restrict__ dh_hist,
                                                           float* __restrict__ dh0,
                                                           bf16* __restrict__ dv_new,
                                                           float scale,
                                                           int heads,
                                                           int seq,
                                                           const int* __restrict__ chunk_token,
                                                           const int* __restrict__ chunk_rows,
                                                           const int* __restrict__ chunk_offsets,
                                                           int nt,
                                                           int docs) {
    constexpr int kSF = BV + 4;
    constexpr int kSB = BV + 8;
    constexpr int kST = kChunk + 4;
    constexpr int kN = BV / 8;
    const int v0 = blockIdx.x * BV;
    const int bh_state = blockIdx.y;
    const int hh = bh_state % heads;
    const int bd = bh_state / heads;
    const int doc = bd % docs;
    const int b = bd / docs;
    const int bh = b * heads + hh;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    extern __shared__ __align__(16) char smem_raw[];
    float* sDH = reinterpret_cast<float*>(smem_raw);
    bf16* sK = reinterpret_cast<bf16*>(sDH + kDim * kSF);
    bf16* sBdv = sK + kChunk * kStride128;
    bf16* sDo = sBdv + kChunk * kSB;
    float* sExpW = reinterpret_cast<float*>(sDo + kChunk * kSB);
    float* sExpK = sExpW + kChunk;
    bf16* sT = sK;  // q/w^T tiles reuse k once the first GEMM is done

    for (int idx = tid; idx < kDim * (BV / 4); idx += kThreads) {
        const int kk = idx / (BV / 4);
        const int col = (idx % (BV / 4)) * 4;
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dht != nullptr)
            val = *reinterpret_cast<const float4*>(
                dht + ((int64_t)bh_state * kDim + kk) * kDim + v0 + col);
        *reinterpret_cast<float4*>(sDH + kk * kSF + col) = val;
    }
    __syncthreads();

    const int c_begin = Packed ? chunk_offsets[doc] : 0;
    const int c_end = Packed ? chunk_offsets[doc + 1] : nt;
    for (int c = c_end - 1; c >= c_begin; --c) {
        const ChunkView view = load_chunk_view<Packed>(c, chunk_token, chunk_rows);
        const int rows = Packed ? view.rows : kChunk;
        const int64_t token0 = (int64_t)bh * seq + view.token0;
        const int64_t hbase = ((int64_t)bh * nt + c) * kDim * kDim;
        if (tid < kChunk) {
            const float gv = load_gate_value(g, token0, tid, rows);
            const float glast = load_gate_value(g, token0, kChunk - 1, rows);
            sExpW[tid] = __expf(gv);
            sExpK[tid] = __expf(glast - gv);
        }
        __syncthreads();

        for (int idx = tid; idx < kDim * (BV / 8); idx += kThreads) {
            const int kk = idx / (BV / 8);
            const int col = (idx % (BV / 8)) * 8;
            float* src = sDH + kk * kSF + col;
            uint4 out;
            out.x = pack2f(src[0], src[1]);
            out.y = pack2f(src[2], src[3]);
            out.z = pack2f(src[4], src[5]);
            out.w = pack2f(src[6], src[7]);
            *reinterpret_cast<uint4*>(dh_hist + hbase + kk * kDim + v0 + col) = out;
        }
        const float e_last = sExpW[kChunk - 1];

        const bf16* k_chunk = k + token0 * kDim;
        for (int idx = tid; idx < kChunk * (kDim / 8); idx += kThreads) {
            const int rr = idx / (kDim / 8);
            const int cc = (idx % (kDim / 8)) * 8;
            uint4 pack = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows)
                pack = *reinterpret_cast<const uint4*>(k_chunk + rr * kDim + cc);
            const float sc = sExpK[rr];
            uint4 out;
            const float2 f0 = unpack2(pack.x);
            const float2 f1 = unpack2(pack.y);
            const float2 f2 = unpack2(pack.z);
            const float2 f3 = unpack2(pack.w);
            out.x = pack2f(f0.x * sc, f0.y * sc);
            out.y = pack2f(f1.x * sc, f1.y * sc);
            out.z = pack2f(f2.x * sc, f2.y * sc);
            out.w = pack2f(f3.x * sc, f3.y * sc);
            *reinterpret_cast<uint4*>(sK + rr * kStride128 + cc) = out;
        }
        __syncthreads();

        const int row = warp * 16;
        float acc[kN][4];
#pragma unroll
        for (int n = 0; n < kN; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        for (int ks = 0; ks < kDim; ks += 16) {
            unsigned af[4];
            ld_a(af, sK, kStride128, row, ks, lane);
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                unsigned bf[2];
                ld_b_row_f32(bf, sDH, kSF, ks, n * 8, lane);
                mma_acc(acc[n], af, bf);
            }
        }
        const int r0 = row + gid;
        const int r1 = r0 + 8;
        const bf16* dvl_chunk = dv_local + token0 * kDim;
        bf16* dvn_chunk = dv_new + token0 * kDim;
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = v0 + col + e;
                const float d0 = r0 < rows ? to_f32(dvl_chunk[r0 * kDim + j]) : 0.0f;
                const float d1 = r1 < rows ? to_f32(dvl_chunk[r1 * kDim + j]) : 0.0f;
                const bf16 b0 = to_bf16(d0 + acc[n][e]);
                const bf16 b1 = to_bf16(d1 + acc[n][2 + e]);
                sBdv[r0 * kSB + col + e] = b0;
                sBdv[r1 * kSB + col + e] = b1;
                if (r0 < rows) dvn_chunk[r0 * kDim + j] = b0;
                if (r1 < rows) dvn_chunk[r1 * kDim + j] = b1;
            }
        }
        __syncthreads();

        const bf16* q_chunk = q + token0 * kDim;
        const int d = tid;
#pragma unroll 4
        for (int t = 0; t < kChunk; ++t) {
            const float qv = t < rows ? to_f32(q_chunk[t * kDim + d]) : 0.0f;
            sT[d * kST + t] = to_bf16(qv * sExpW[t] * scale);
        }
        const int do_row_stride = heads * kDim;
        const bf16* do_base =
            do_tm + (((int64_t)b * seq + view.token0) * heads + hh) * kDim + v0;
        for (int idx = tid; idx < kChunk * (BV / 8); idx += kThreads) {
            const int rr = idx / (BV / 8);
            const int col = (idx % (BV / 8)) * 8;
            uint4 pack = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows)
                pack = *reinterpret_cast<const uint4*>(do_base + rr * do_row_stride + col);
            *reinterpret_cast<uint4*>(sDo + rr * kSB + col) = pack;
        }
        __syncthreads();

        float accQ[2][kN][4];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
            for (int n = 0; n < kN; ++n)
                accQ[rr][n][0] = accQ[rr][n][1] = accQ[rr][n][2] = accQ[rr][n][3] = 0.0f;
        for (int ks = 0; ks < kChunk; ks += 16) {
            unsigned af[2][4];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr)
                ld_a(af[rr], sT, kST, warp * 32 + rr * 16, ks, lane);
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                unsigned bf[2];
                ld_b_row(bf, sDo, kSB, ks, n * 8, lane);
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) mma_acc(accQ[rr][n], af[rr], bf);
            }
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int kk0 = warp * 32 + rr * 16 + gid;
            const int kk1 = kk0 + 8;
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                const int col = n * 8 + 2 * t4;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    sDH[kk0 * kSF + col + e] =
                        e_last * sDH[kk0 * kSF + col + e] + accQ[rr][n][e];
                    sDH[kk1 * kSF + col + e] =
                        e_last * sDH[kk1 * kSF + col + e] + accQ[rr][n][2 + e];
                }
            }
        }
        __syncthreads();

        const bf16* w_chunk = w + token0 * kDim;
#pragma unroll 4
        for (int t = 0; t < kChunk; ++t) {
            const float wv = t < rows ? to_f32(w_chunk[t * kDim + d]) : 0.0f;
            sT[d * kST + t] = to_bf16(wv * sExpW[t]);
        }
        __syncthreads();

        float accW[2][kN][4];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
            for (int n = 0; n < kN; ++n)
                accW[rr][n][0] = accW[rr][n][1] = accW[rr][n][2] = accW[rr][n][3] = 0.0f;
        for (int ks = 0; ks < kChunk; ks += 16) {
            unsigned af[2][4];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr)
                ld_a(af[rr], sT, kST, warp * 32 + rr * 16, ks, lane);
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                unsigned bf[2];
                ld_b_row(bf, sBdv, kSB, ks, n * 8, lane);
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) mma_acc(accW[rr][n], af[rr], bf);
            }
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int kk0 = warp * 32 + rr * 16 + gid;
            const int kk1 = kk0 + 8;
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                const int col = n * 8 + 2 * t4;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    sDH[kk0 * kSF + col + e] -= accW[rr][n][e];
                    sDH[kk1 * kSF + col + e] -= accW[rr][n][2 + e];
                }
            }
        }
        __syncthreads();
    }

    if (dh0 != nullptr) {
        for (int idx = tid; idx < kDim * (BV / 4); idx += kThreads) {
            const int kk = idx / (BV / 4);
            const int col = (idx % (BV / 4)) * 4;
            *reinterpret_cast<float4*>(
                dh0 + ((int64_t)bh_state * kDim + kk) * kDim + v0 + col) =
                *reinterpret_cast<const float4*>(sDH + kk * kSF + col);
        }
    }
}

// ---------------------------------------------------------------- dqkwg

constexpr int kDqkwgSharedBytes =
    10 * kChunk * kStrideV * static_cast<int>(sizeof(bf16)) +
    2 * kChunk * static_cast<int>(sizeof(float)) +
    8 * static_cast<int>(sizeof(float));

template <bool Packed>
__global__ void __launch_bounds__(kThreads) bwd_dqkwg_kernel(const bf16* __restrict__ q,
                                                             const bf16* __restrict__ k,
                                                             const bf16* __restrict__ v_new,
                                                             const bf16* __restrict__ w,
                                                             const float* __restrict__ g,
                                                             const bf16* __restrict__ h,
                                                             const bf16* __restrict__ dh,
                                                             const bf16* __restrict__ do_tm,
                                                             const bf16* __restrict__ dv,
                                                             bf16* __restrict__ dq,
                                                             bf16* __restrict__ dk,
                                                             bf16* __restrict__ dw,
                                                             float* __restrict__ dg,
                                                             float scale,
                                                             int batch,
                                                             int heads,
                                                             int seq,
                                                             const int* __restrict__ chunk_token,
                                                             const int* __restrict__ chunk_rows,
                                                             int nt) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const ChunkView view = load_chunk_view<Packed>(c, chunk_token, chunk_rows);
    const int rows = Packed ? view.rows : kChunk;
    if (rows == 0) return;
    const int kt = blockIdx.z;
    const int k0 = kt * 64;
    const int hh = bh % heads;
    const int b = bh / heads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int64_t token0 = (int64_t)bh * seq + view.token0;

    extern __shared__ __align__(16) char smem_raw[];
    bf16* sDo = reinterpret_cast<bf16*>(smem_raw);
    bf16* sVn = sDo + kChunk * kStrideV;
    bf16* sH = sVn + kChunk * kStrideV;
    bf16* sDH = sH + kChunk * kStrideV;
    bf16* sDv = sDH + kChunk * kStrideV;
    bf16* sQ = sDv + kChunk * kStrideV;
    bf16* sK = sQ + kChunk * kStrideV;
    bf16* sW = sK + kChunk * kStrideV;
    bf16* sDs = sW + kChunk * kStrideV;
    bf16* sDsT = sDs + kChunk * kStrideV;
    float* sG = reinterpret_cast<float*>(sDsT + kChunk * kStrideV);
    float* sDg = sG + kChunk;
    float* sRed = sDg + kChunk;

    if (tid < kChunk) {
        sG[tid] = load_gate_value(g, token0, tid, rows);
        sDg[tid] = 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < kChunk * 64; idx += kThreads) {
        const int rr = idx >> 6;
        const int col = idx & 63;
        const int64_t off = token0 * kDim + (int64_t)rr * kDim + k0 + col;
        if (rr < rows) {
            sQ[rr * kStrideV + col] = q[off];
            sK[rr * kStrideV + col] = k[off];
            sW[rr * kStrideV + col] = w[off];
        } else {
            sQ[rr * kStrideV + col] = to_bf16(0.0f);
            sK[rr * kStrideV + col] = to_bf16(0.0f);
            sW[rr * kStrideV + col] = to_bf16(0.0f);
        }
    }

    float ds[8][4], dq_acc[8][4], dk_acc[8][4], dw_acc[8][4];
    zero_frags(ds);
    zero_frags(dq_acc);
    zero_frags(dk_acc);
    zero_frags(dw_acc);
    float acc_hdh = 0.0f;
    const int row = warp * 16;

    for (int vt = 0; vt < 2; ++vt) {
        const int v0 = vt * 64;
        for (int idx = tid; idx < kChunk * 64; idx += kThreads) {
            const int rr = idx >> 6;
            const int col = idx & 63;
            sDo[rr * kStrideV + col] =
                rr < rows
                    ? do_tm[(((int64_t)b * seq + view.token0 + rr) * heads + hh) * kDim + v0 + col]
                    : to_bf16(0.0f);
            sVn[rr * kStrideV + col] =
                rr < rows ? v_new[token0 * kDim + (int64_t)rr * kDim + v0 + col] : to_bf16(0.0f);
            sDv[rr * kStrideV + col] =
                rr < rows ? dv[token0 * kDim + (int64_t)rr * kDim + v0 + col] : to_bf16(0.0f);
            const int64_t hoff = (((int64_t)bh * nt + c) * kDim + k0 + rr) * kDim + v0 + col;
            sH[rr * kStrideV + col] = h[hoff];
            sDH[rr * kStrideV + col] = dh[hoff];
        }
        __syncthreads();
        for (int idx = tid; idx < kChunk * 64; idx += kThreads) {
            const int rr = idx >> 6;
            const int col = idx & 63;
            acc_hdh += to_f32(sH[rr * kStrideV + col]) * to_f32(sDH[rr * kStrideV + col]);
        }
        gemm_64x64x64<true>(ds, sDo, kStrideV, sVn, kStrideV, row, lane);
        gemm_64x64x64<true>(dq_acc, sDo, kStrideV, sH, kStrideV, row, lane);
        gemm_64x64x64<true>(dk_acc, sVn, kStrideV, sDH, kStrideV, row, lane);
        gemm_64x64x64<true>(dw_acc, sDv, kStrideV, sH, kStrideV, row, lane);
        __syncthreads();
    }

    const int r0 = row + gid;
    const int r1 = r0 + 8;
    float acc_kdk = 0.0f;

    // dq: scale by exp(G_i) * scale, fold into dg rows.
    {
        const float e0 = __expf(sG[r0]) * scale;
        const float e1 = __expf(sG[r1]) * scale;
        float row0 = 0.0f, row1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
            dq_acc[n][0] *= e0;
            dq_acc[n][1] *= e0;
            dq_acc[n][2] *= e1;
            dq_acc[n][3] *= e1;
            row0 += dq_acc[n][0] * to_f32(sQ[r0 * kStrideV + col]) +
                    dq_acc[n][1] * to_f32(sQ[r0 * kStrideV + col + 1]);
            row1 += dq_acc[n][2] * to_f32(sQ[r1 * kStrideV + col]) +
                    dq_acc[n][3] * to_f32(sQ[r1 * kStrideV + col + 1]);
        }
        row0 = reduce_row(row0);
        row1 = reduce_row(row1);
        if (t4 == 0) {
            atomicAdd(&sDg[r0], row0);
            atomicAdd(&sDg[r1], row1);
        }
    }

    // dk: scale by exp(G_last - G_i), fold into dg rows and the dg_last scalar.
    {
        const float glast = sG[kChunk - 1];
        const float f0 = __expf(glast - sG[r0]);
        const float f1 = __expf(glast - sG[r1]);
        float row0 = 0.0f, row1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
            dk_acc[n][0] *= f0;
            dk_acc[n][1] *= f0;
            dk_acc[n][2] *= f1;
            dk_acc[n][3] *= f1;
            const float k00 = to_f32(sK[r0 * kStrideV + col]);
            const float k01 = to_f32(sK[r0 * kStrideV + col + 1]);
            const float k10 = to_f32(sK[r1 * kStrideV + col]);
            const float k11 = to_f32(sK[r1 * kStrideV + col + 1]);
            row0 += dk_acc[n][0] * k00 + dk_acc[n][1] * k01;
            row1 += dk_acc[n][2] * k10 + dk_acc[n][3] * k11;
        }
        acc_kdk += row0 + row1;
        row0 = reduce_row(row0);
        row1 = reduce_row(row1);
        if (t4 == 0) {
            atomicAdd(&sDg[r0], -row0);
            atomicAdd(&sDg[r1], -row1);
        }
    }

    // dw: scale by exp(G_i), store -dw, fold into dg rows.
    {
        const float e0 = __expf(sG[r0]);
        const float e1 = __expf(sG[r1]);
        float row0 = 0.0f, row1 = 0.0f;
        bf16* dw_out = dw + token0 * kDim + k0;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
            dw_acc[n][0] *= e0;
            dw_acc[n][1] *= e0;
            dw_acc[n][2] *= e1;
            dw_acc[n][3] *= e1;
            row0 += dw_acc[n][0] * to_f32(sW[r0 * kStrideV + col]) +
                    dw_acc[n][1] * to_f32(sW[r0 * kStrideV + col + 1]);
            row1 += dw_acc[n][2] * to_f32(sW[r1 * kStrideV + col]) +
                    dw_acc[n][3] * to_f32(sW[r1 * kStrideV + col + 1]);
            st_c_bf16_scaled_rows(dw_acc[n], dw_out, kDim, row, n * 8, lane, -1.0f, rows);
        }
        row0 = reduce_row(row0);
        row1 = reduce_row(row1);
        if (t4 == 0) {
            atomicAdd(&sDg[r0], -row0);
            atomicAdd(&sDg[r1], -row1);
        }
    }

    // ds transform + qk for the gate gradient.
    {
        float qk[8][4];
        zero_frags(qk);
        gemm_64x64x64<true>(qk, sQ, kStrideV, sK, kStrideV, row, lane);

        float col_local[8][2];
#pragma unroll
        for (int n = 0; n < 8; ++n) col_local[n][0] = col_local[n][1] = 0.0f;
        float row0 = 0.0f, row1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = col + e;
                const float d0 = r0 >= j ? ds[n][e] * __expf(sG[r0] - sG[j]) * scale : 0.0f;
                const float d1 = r1 >= j ? ds[n][2 + e] * __expf(sG[r1] - sG[j]) * scale : 0.0f;
                const bf16 b0 = to_bf16(d0);
                const bf16 b1 = to_bf16(d1);
                sDs[r0 * kStrideV + j] = b0;
                sDs[r1 * kStrideV + j] = b1;
                sDsT[j * kStrideV + r0] = b0;
                sDsT[j * kStrideV + r1] = b1;
                const float d2_0 = d0 * qk[n][e];
                const float d2_1 = d1 * qk[n][2 + e];
                row0 += d2_0;
                row1 += d2_1;
                col_local[n][e] += d2_0 + d2_1;
            }
        }
        row0 = reduce_row(row0);
        row1 = reduce_row(row1);
        if (t4 == 0) {
            atomicAdd(&sDg[r0], row0);
            atomicAdd(&sDg[r1], row1);
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            col_local[n][0] = reduce_gid(col_local[n][0]);
            col_local[n][1] = reduce_gid(col_local[n][1]);
        }
        if (gid == 0) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col = n * 8 + 2 * t4;
                atomicAdd(&sDg[col], -col_local[n][0]);
                atomicAdd(&sDg[col + 1], -col_local[n][1]);
            }
        }
    }
    __syncthreads();

    gemm_64x64x64<false>(dq_acc, sDs, kStrideV, sK, kStrideV, row, lane);
    gemm_64x64x64<false>(dk_acc, sDsT, kStrideV, sQ, kStrideV, row, lane);
    bf16* dq_out = dq + token0 * kDim + k0;
    bf16* dk_out = dk + token0 * kDim + k0;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        st_c_bf16_rows(dq_acc[n], dq_out, kDim, row, n * 8, lane, rows);
        st_c_bf16_rows(dk_acc[n], dk_out, kDim, row, n * 8, lane, rows);
    }

    acc_hdh += __shfl_xor_sync(0xffffffffu, acc_hdh, 16);
    acc_hdh += __shfl_xor_sync(0xffffffffu, acc_hdh, 8);
    acc_hdh += __shfl_xor_sync(0xffffffffu, acc_hdh, 4);
    acc_hdh += __shfl_xor_sync(0xffffffffu, acc_hdh, 2);
    acc_hdh += __shfl_xor_sync(0xffffffffu, acc_hdh, 1);
    acc_kdk += __shfl_xor_sync(0xffffffffu, acc_kdk, 16);
    acc_kdk += __shfl_xor_sync(0xffffffffu, acc_kdk, 8);
    acc_kdk += __shfl_xor_sync(0xffffffffu, acc_kdk, 4);
    acc_kdk += __shfl_xor_sync(0xffffffffu, acc_kdk, 2);
    acc_kdk += __shfl_xor_sync(0xffffffffu, acc_kdk, 1);
    if (lane == 0) {
        sRed[warp * 2] = acc_hdh;
        sRed[warp * 2 + 1] = acc_kdk;
    }
    __syncthreads();
    if (tid == 0) {
        float hdh = 0.0f, kdk = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            hdh += sRed[w * 2];
            kdk += sRed[w * 2 + 1];
        }
        atomicAdd(&sDg[rows - 1], __expf(sG[kChunk - 1]) * hdh + kdk);
    }
    __syncthreads();
    if (tid < rows) {
        const int64_t index =
            ((int64_t)kt * batch * heads + bh) * seq + view.token0 + tid;
        dg[index] = sDg[tid];
    }
}

// ---------------------------------------------------------------- wy_bwd

constexpr int kWyBwdSharedBytes =
    10 * kChunk * kStrideV * static_cast<int>(sizeof(bf16)) +
    3 * kChunk * static_cast<int>(sizeof(float));

template <bool Packed>
__global__ void __launch_bounds__(kThreads) wy_bwd_kernel(const bf16* __restrict__ k,
                                                          const bf16* __restrict__ v,
                                                          const float* __restrict__ beta,
                                                          const float* __restrict__ g,
                                                          const bf16* __restrict__ aw,
                                                          const bf16* __restrict__ au,
                                                          const bf16* __restrict__ dw,
                                                          const bf16* __restrict__ du,
                                                          bf16* __restrict__ dk,
                                                          bf16* __restrict__ dv,
                                                          float* __restrict__ dbeta,
                                                          float* __restrict__ dg,
                                                          int heads,
                                                          int seq,
                                                          const int* __restrict__ chunk_token,
                                                          const int* __restrict__ chunk_rows,
                                                          int nt) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const ChunkView view = load_chunk_view<Packed>(c, chunk_token, chunk_rows);
    const int rows = Packed ? view.rows : kChunk;
    if (rows == 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int64_t token0 = (int64_t)bh * seq + view.token0;

    extern __shared__ __align__(16) char smem_raw[];
    bf16* sAw = reinterpret_cast<bf16*>(smem_raw);
    bf16* sAu = sAw + kChunk * kStrideV;
    bf16* sK = sAu + kChunk * kStrideV;
    bf16* sDw = sK + kChunk * kStrideV;
    bf16* sV = sDw + kChunk * kStrideV;
    bf16* sDu = sV + kChunk * kStrideV;
    bf16* p0 = sDu + kChunk * kStrideV;
    bf16* p1 = p0 + kChunk * kStrideV;
    bf16* p2 = p1 + kChunk * kStrideV;
    bf16* p3 = p2 + kChunk * kStrideV;
    float* sG = reinterpret_cast<float*>(p3 + kChunk * kStrideV);
    float* sBeta = sG + kChunk;
    float* sDg = sBeta + kChunk;

    const int64_t aw_base = ((int64_t)bh * nt + c) * kChunk * kChunk;
    for (int idx = tid; idx < kChunk * kChunk / 8; idx += kThreads) {
        const int rr = idx / 8;
        const int col = (idx % 8) * 8;
        *reinterpret_cast<uint4*>(sAw + rr * kStrideV + col) =
            *reinterpret_cast<const uint4*>(aw + aw_base + rr * kChunk + col);
        *reinterpret_cast<uint4*>(sAu + rr * kStrideV + col) =
            *reinterpret_cast<const uint4*>(au + aw_base + rr * kChunk + col);
    }
    if (tid < kChunk) {
        sG[tid] = load_gate_value(g, token0, tid, rows);
        sBeta[tid] = load_beta_value(beta, token0, tid, rows);
        sDg[tid] = 0.0f;
    }
    __syncthreads();

    const int row = warp * 16;
    const int r0 = row + gid;
    const int r1 = r0 + 8;
    const float b0 = sBeta[r0];
    const float b1 = sBeta[r1];

    float dbeta0 = 0.0f, dbeta1 = 0.0f;
    float dA_w[8][4];
    zero_frags(dA_w);

    // Transpose Aw -> p1 once for the K pass.
    transpose_shared(p1, sAw, tid);
    __syncthreads();

    // K pass: dA_w = dw @ (beta*k)^T, dk_partial = Aw^T @ dw * beta
    for (int kt = 0; kt < 2; ++kt) {
        const int k0 = kt * 64;
        for (int idx = tid; idx < kChunk * 64; idx += kThreads) {
            const int rr = idx >> 6;
            const int col = idx & 63;
            const int64_t off = token0 * kDim + (int64_t)rr * kDim + k0 + col;
            if (rr < rows) {
                sK[rr * kStrideV + col] = k[off];
                sDw[rr * kStrideV + col] = dw[off];
            } else {
                sK[rr * kStrideV + col] = to_bf16(0.0f);
                sDw[rr * kStrideV + col] = to_bf16(0.0f);
            }
            p0[rr * kStrideV + col] = to_bf16(to_f32(sK[rr * kStrideV + col]) * sBeta[rr]);
        }
        __syncthreads();
        gemm_64x64x64<true>(dA_w, sDw, kStrideV, p0, kStrideV, row, lane);

        float dk_beta[8][4];
        zero_frags(dk_beta);
        gemm_64x64x64<false>(dk_beta, p1, kStrideV, sDw, kStrideV, row, lane);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
            dbeta0 += dk_beta[n][0] * to_f32(sK[r0 * kStrideV + col]) +
                      dk_beta[n][1] * to_f32(sK[r0 * kStrideV + col + 1]);
            dbeta1 += dk_beta[n][2] * to_f32(sK[r1 * kStrideV + col]) +
                      dk_beta[n][3] * to_f32(sK[r1 * kStrideV + col + 1]);
            dk_beta[n][0] *= b0;
            dk_beta[n][1] *= b0;
            dk_beta[n][2] *= b1;
            dk_beta[n][3] *= b1;
        }
        bf16* dk_out = dk + token0 * kDim + k0;
#pragma unroll
        for (int n = 0; n < 8; ++n)
            st_c_bf16_rows(dk_beta[n], dk_out, kDim, row, n * 8, lane, rows);
        __syncthreads();
    }

    // dA_w -> -(Aw^T @ (masked(dA_w) @ Aw^T)), strictly lower, staged in p3.
    {
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = col + e;
                const float v0 = r0 > j ? dA_w[n][e] : 0.0f;
                const float v1 = r1 > j ? dA_w[n][2 + e] : 0.0f;
                p0[r0 * kStrideV + j] = to_bf16(v0);
                p0[r1 * kStrideV + j] = to_bf16(v1);
            }
        }
        __syncthreads();
        float t1[8][4];
        zero_frags(t1);
        gemm_64x64x64<true>(t1, p0, kStrideV, sAw, kStrideV, row, lane);
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                p2[r0 * kStrideV + col + e] = to_bf16(t1[n][e]);
                p2[r1 * kStrideV + col + e] = to_bf16(t1[n][2 + e]);
            }
        }
        __syncthreads();
        float out[8][4];
        zero_frags(out);
        gemm_64x64x64<false>(out, p1, kStrideV, p2, kStrideV, row, lane);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = col + e;
                p3[r0 * kStrideV + j] = to_bf16(r0 > j ? -out[n][e] : 0.0f);
                p3[r1 * kStrideV + j] = to_bf16(r1 > j ? -out[n][2 + e] : 0.0f);
            }
        }
        __syncthreads();
    }

    // Transpose Au -> p1 for the V pass.
    transpose_shared(p1, sAu, tid);
    __syncthreads();

    float dA_v[8][4];
    zero_frags(dA_v);
    for (int vt = 0; vt < 2; ++vt) {
        const int v0 = vt * 64;
        for (int idx = tid; idx < kChunk * 64; idx += kThreads) {
            const int rr = idx >> 6;
            const int col = idx & 63;
            const int64_t off = token0 * kDim + (int64_t)rr * kDim + v0 + col;
            if (rr < rows) {
                sV[rr * kStrideV + col] = v[off];
                sDu[rr * kStrideV + col] = du[off];
            } else {
                sV[rr * kStrideV + col] = to_bf16(0.0f);
                sDu[rr * kStrideV + col] = to_bf16(0.0f);
            }
            p0[rr * kStrideV + col] = to_bf16(to_f32(sV[rr * kStrideV + col]) * sBeta[rr]);
        }
        __syncthreads();
        gemm_64x64x64<true>(dA_v, sDu, kStrideV, p0, kStrideV, row, lane);

        float dv_beta[8][4];
        zero_frags(dv_beta);
        gemm_64x64x64<false>(dv_beta, p1, kStrideV, sDu, kStrideV, row, lane);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
            dbeta0 += dv_beta[n][0] * to_f32(sV[r0 * kStrideV + col]) +
                      dv_beta[n][1] * to_f32(sV[r0 * kStrideV + col + 1]);
            dbeta1 += dv_beta[n][2] * to_f32(sV[r1 * kStrideV + col]) +
                      dv_beta[n][3] * to_f32(sV[r1 * kStrideV + col + 1]);
            dv_beta[n][0] *= b0;
            dv_beta[n][1] *= b0;
            dv_beta[n][2] *= b1;
            dv_beta[n][3] *= b1;
        }
        bf16* dv_out = dv + token0 * kDim + v0;
#pragma unroll
        for (int n = 0; n < 8; ++n)
            st_c_bf16_rows(dv_beta[n], dv_out, kDim, row, n * 8, lane, rows);
        __syncthreads();
    }

    // dA_v -> -(Au^T @ (masked(dA_v) @ Au^T)), strictly lower, then * exp(G_i-G_j)
    float gA_v[8][4];
    {
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = col + e;
                const float v0 = r0 > j ? dA_v[n][e] : 0.0f;
                const float v1 = r1 > j ? dA_v[n][2 + e] : 0.0f;
                p0[r0 * kStrideV + j] = to_bf16(v0);
                p0[r1 * kStrideV + j] = to_bf16(v1);
            }
        }
        __syncthreads();
        float t1[8][4];
        zero_frags(t1);
        gemm_64x64x64<true>(t1, p0, kStrideV, sAu, kStrideV, row, lane);
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                p2[r0 * kStrideV + col + e] = to_bf16(t1[n][e]);
                p2[r1 * kStrideV + col + e] = to_bf16(t1[n][2 + e]);
            }
        }
        __syncthreads();
        float out[8][4];
        zero_frags(out);
        gemm_64x64x64<false>(out, p1, kStrideV, p2, kStrideV, row, lane);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = col + e;
                const float v0 = r0 > j ? -out[n][e] * __expf(sG[r0] - sG[j]) : 0.0f;
                const float v1 = r1 > j ? -out[n][2 + e] * __expf(sG[r1] - sG[j]) : 0.0f;
                gA_v[n][e] = v0;
                gA_v[n][2 + e] = v1;
            }
        }
    }
    // Combined gA = gA_w + gA_v, in p0, plus transpose in p2.
    {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = col + e;
                const bf16 w0 = p3[r0 * kStrideV + j];
                const bf16 w1 = p3[r1 * kStrideV + j];
                p0[r0 * kStrideV + j] = to_bf16(to_f32(w0) + gA_v[n][e]);
                p0[r1 * kStrideV + j] = to_bf16(to_f32(w1) + gA_v[n][2 + e]);
            }
        }
        __syncthreads();
        transpose_shared(p2, p0, tid);
        __syncthreads();
    }

    // Final K pass: b_A = (beta*k) @ k^T, dk += gA @ k * b? + gA^T @ (beta*k)
    float b_A[8][4];
    zero_frags(b_A);
    for (int kt = 0; kt < 2; ++kt) {
        const int k0 = kt * 64;
        for (int idx = tid; idx < kChunk * 64; idx += kThreads) {
            const int rr = idx >> 6;
            const int col = idx & 63;
            const int64_t off = token0 * kDim + (int64_t)rr * kDim + k0 + col;
            if (rr < rows)
                sK[rr * kStrideV + col] = k[off];
            else
                sK[rr * kStrideV + col] = to_bf16(0.0f);
            p3[rr * kStrideV + col] = to_bf16(to_f32(sK[rr * kStrideV + col]) * sBeta[rr]);
        }
        __syncthreads();
        gemm_64x64x64<true>(b_A, p3, kStrideV, sK, kStrideV, row, lane);

        float dk_beta[8][4], dk_second[8][4], dk_existing[8][4];
        zero_frags(dk_beta);
        zero_frags(dk_second);
        gemm_64x64x64<false>(dk_beta, p0, kStrideV, sK, kStrideV, row, lane);
        gemm_64x64x64<false>(dk_second, p2, kStrideV, p3, kStrideV, row, lane);
        bf16* dk_out = dk + token0 * kDim + k0;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            ld_c_bf16_rows(dk_existing[n], dk_out, kDim, row, n * 8, lane, rows);
            const int col = n * 8 + 2 * t4;
            dbeta0 += dk_beta[n][0] * to_f32(sK[r0 * kStrideV + col]) +
                      dk_beta[n][1] * to_f32(sK[r0 * kStrideV + col + 1]);
            dbeta1 += dk_beta[n][2] * to_f32(sK[r1 * kStrideV + col]) +
                      dk_beta[n][3] * to_f32(sK[r1 * kStrideV + col + 1]);
            dk_existing[n][0] += dk_second[n][0] + dk_beta[n][0] * b0;
            dk_existing[n][1] += dk_second[n][1] + dk_beta[n][1] * b0;
            dk_existing[n][2] += dk_second[n][2] + dk_beta[n][2] * b1;
            dk_existing[n][3] += dk_second[n][3] + dk_beta[n][3] * b1;
            st_c_bf16_rows(dk_existing[n], dk_out, kDim, row, n * 8, lane, rows);
        }
        __syncthreads();
    }

    // dg = rowsum(gA_v * b_A) - colsum(gA_v * b_A)
    {
        float row0 = 0.0f, row1 = 0.0f;
        float col_local[8][2];
#pragma unroll
        for (int n = 0; n < 8; ++n) col_local[n][0] = col_local[n][1] = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float v0 = gA_v[n][e] * b_A[n][e];
                const float v1 = gA_v[n][2 + e] * b_A[n][2 + e];
                row0 += v0;
                row1 += v1;
                col_local[n][e] += v0 + v1;
            }
        }
        row0 = reduce_row(row0);
        row1 = reduce_row(row1);
        if (t4 == 0) {
            atomicAdd(&sDg[r0], row0);
            atomicAdd(&sDg[r1], row1);
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            col_local[n][0] = reduce_gid(col_local[n][0]);
            col_local[n][1] = reduce_gid(col_local[n][1]);
        }
        if (gid == 0) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col = n * 8 + 2 * t4;
                atomicAdd(&sDg[col], -col_local[n][0]);
                atomicAdd(&sDg[col + 1], -col_local[n][1]);
            }
        }
    }
    dbeta0 = reduce_row(dbeta0);
    dbeta1 = reduce_row(dbeta1);
    __syncthreads();
    if (tid < rows) dg[token0 + tid] = sDg[tid];
    if (t4 == 0) {
        if (r0 < rows) dbeta[token0 + r0] = dbeta0;
        if (r1 < rows) dbeta[token0 + r1] = dbeta1;
    }
}

// ---------------------------------------------------------------- bwd_prep

constexpr int kPrepSharedBytes =
    2 * kDim * kStrideV * static_cast<int>(sizeof(bf16));

__device__ __forceinline__ void prep_norm_phase(const bf16* __restrict__ raw,
                                                const bf16* __restrict__ dgrad,
                                                bf16* __restrict__ out,
                                                int64_t raw_batch_stride,
                                                int64_t out_batch_stride,
                                                bf16* sX,
                                                bf16* sDy,
                                                int tid,
                                                int bh,
                                                int token0,
                                                int rows,
                                                int heads,
                                                int seq,
                                                float eps) {
    const int hh = bh % heads;
    const int b = bh / heads;
    const int64_t base_raw =
        (int64_t)b * raw_batch_stride + (int64_t)hh * kDim * seq + token0;
    const int64_t base_dy = ((int64_t)bh * seq + token0) * kDim;
    for (int idx = tid; idx < kChunk * kDim; idx += kThreads) {
        const int d = idx >> 6;
        const int t = idx & 63;
        sX[d * kStrideV + t] =
            t < rows ? raw[base_raw + (int64_t)d * seq + t] : to_bf16(0.0f);
    }
    for (int idx = tid; idx < kChunk * kDim; idx += kThreads) {
        const int t = idx >> 7;
        const int d = idx & 127;
        sDy[d * kStrideV + t] =
            t < rows ? dgrad[base_dy + (int64_t)t * kDim + d] : to_bf16(0.0f);
    }
    __syncthreads();

    const int t = tid >> 1;
    const int part = tid & 1;
    float sumsq = 0.0f;
#pragma unroll
    for (int r = 0; r < 64; ++r) {
        const int d = part * 64 + r;
        const float x = to_f32(sX[d * kStrideV + t]);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq += __shfl_xor_sync(0xffffffffu, sumsq, 1);
    const float rstd = rsqrtf(sumsq + eps);
    float dot = 0.0f;
#pragma unroll
    for (int r = 0; r < 64; ++r) {
        const int d = part * 64 + r;
        const float xn = to_f32(sX[d * kStrideV + t]) * rstd;
        dot += to_f32(sDy[d * kStrideV + t]) * xn;
    }
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
#pragma unroll
    for (int r = 0; r < 64; ++r) {
        const int d = part * 64 + r;
        const float xn = to_f32(sX[d * kStrideV + t]) * rstd;
        const float dy = to_f32(sDy[d * kStrideV + t]);
        sX[d * kStrideV + t] = to_bf16(rstd * (dy - xn * dot));
    }
    __syncthreads();

    const int64_t base_out =
        (int64_t)b * out_batch_stride + (int64_t)hh * kDim * seq + token0;
    for (int idx = tid; idx < kChunk * kDim; idx += kThreads) {
        const int d = idx >> 6;
        const int tt = idx & 63;
        if (tt < rows) out[base_out + (int64_t)d * seq + tt] = sX[d * kStrideV + tt];
    }
    __syncthreads();
}

__device__ __forceinline__ void prep_transpose_phase(const bf16* __restrict__ dgrad,
                                                     bf16* __restrict__ out,
                                                     int64_t out_batch_stride,
                                                     bf16* sX,
                                                     int tid,
                                                     int bh,
                                                     int token0,
                                                     int rows,
                                                     int heads,
                                                     int seq) {
    const int hh = bh % heads;
    const int b = bh / heads;
    const int64_t base_dy = ((int64_t)bh * seq + token0) * kDim;
    for (int idx = tid; idx < kChunk * kDim; idx += kThreads) {
        const int t = idx >> 7;
        const int d = idx & 127;
        sX[d * kStrideV + t] =
            t < rows ? dgrad[base_dy + (int64_t)t * kDim + d] : to_bf16(0.0f);
    }
    __syncthreads();
    const int64_t base_out =
        (int64_t)b * out_batch_stride + (int64_t)hh * kDim * seq + token0;
    for (int idx = tid; idx < kChunk * kDim; idx += kThreads) {
        const int d = idx >> 6;
        const int tt = idx & 63;
        if (tt < rows) out[base_out + (int64_t)d * seq + tt] = sX[d * kStrideV + tt];
    }
    __syncthreads();
}

template <bool Packed>
__global__ void __launch_bounds__(kThreads) bwd_prep_kernel(const bf16* __restrict__ q,
                                                            const bf16* __restrict__ k,
                                                            const bf16* __restrict__ v,
                                                            const bf16* __restrict__ dq,
                                                            const bf16* __restrict__ dk,
                                                            const bf16* __restrict__ dv,
                                                            bf16* __restrict__ dq_out,
                                                            bf16* __restrict__ dk_out,
                                                            bf16* __restrict__ dv_out,
                                                            int64_t q_batch_stride,
                                                            int64_t k_batch_stride,
                                                            int64_t v_batch_stride,
                                                            int64_t dq_batch_stride,
                                                            int64_t dk_batch_stride,
                                                            int64_t dv_batch_stride,
                                                            int heads,
                                                            int seq,
                                                            float eps,
                                                            const int* __restrict__ chunk_token,
                                                            const int* __restrict__ chunk_rows,
                                                            int nt) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const ChunkView view = load_chunk_view<Packed>(c, chunk_token, chunk_rows);
    const int rows = Packed ? view.rows : kChunk;
    if (rows == 0) return;
    const int tid = threadIdx.x;
    extern __shared__ __align__(16) char smem_raw[];
    bf16* sX = reinterpret_cast<bf16*>(smem_raw);
    bf16* sDy = sX + kDim * kStrideV;

    prep_norm_phase(q, dq, dq_out, q_batch_stride, dq_batch_stride, sX, sDy, tid, bh,
                    view.token0, rows, heads, seq, eps);
    prep_norm_phase(k, dk, dk_out, k_batch_stride, dk_batch_stride, sX, sDy, tid, bh,
                    view.token0, rows, heads, seq, eps);
    prep_transpose_phase(dv, dv_out, dv_batch_stride, sX, tid, bh, view.token0, rows,
                         heads, seq);
}

// ---------------------------------------------------------------- bwd_gates

template <bool Packed>
__global__ void __launch_bounds__(64) bwd_gates_kernel(const float* __restrict__ dg_part,
                                                       const float* __restrict__ dbeta,
                                                       float* __restrict__ dg_out,
                                                       float* __restrict__ dbeta_out,
                                                       int batch,
                                                       int heads,
                                                       int seq,
                                                       const int* __restrict__ chunk_token,
                                                       const int* __restrict__ chunk_rows,
                                                       int nt) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const ChunkView view = load_chunk_view<Packed>(c, chunk_token, chunk_rows);
    const int rows = Packed ? view.rows : kChunk;
    if (rows == 0) return;
    const int tid = threadIdx.x;
    const int hh = bh % heads;
    const int b = bh / heads;
    extern __shared__ float sDg[];
    const int64_t token = (int64_t)bh * seq + view.token0 + tid;
    const int64_t stride = (int64_t)batch * heads * seq;
    sDg[tid] = tid < rows ? dg_part[token] + dg_part[stride + token] : 0.0f;
    const float db = tid < rows ? dbeta[token] : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int j = tid; j < rows; ++j) acc += sDg[j];
    if (tid < rows) {
        const int64_t out = ((int64_t)b * seq + view.token0 + tid) * heads + hh;
        dg_out[out] = acc;
        dbeta_out[out] = db;
    }
}

} // namespace

template <bool Packed>
void launch_bwd_dv_local_impl(const BwdDvLocalParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(bwd_dv_local_kernel<Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kDvLocalSharedBytes));
        configured = true;
    }
    bwd_dv_local_kernel<Packed>
        <<<dim3(p.nt, p.batch * p.heads), kThreads, kDvLocalSharedBytes, stream>>>(
            reinterpret_cast<const bf16*>(p.q), reinterpret_cast<const bf16*>(p.k), p.g,
            reinterpret_cast<const bf16*>(p.do_tm), reinterpret_cast<bf16*>(p.dv), p.scale,
            p.heads, p.seq, p.chunk_token, p.chunk_rows, p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_bwd_dv_local(const BwdDvLocalParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_bwd_dv_local_impl<true>(p, stream);
    else
        launch_bwd_dv_local_impl<false>(p, stream);
}

template <int BV, bool Packed>
void launch_bwd_dhu_impl(const BwdDhuParams& p, cudaStream_t stream) {
    constexpr int kBytes = dhu_shared_bytes<BV>();
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(bwd_dhu_kernel<BV, Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kBytes));
        configured = true;
    }
    const dim3 grid(128 / BV, p.batch * p.heads * p.docs);
    bwd_dhu_kernel<BV, Packed><<<grid, kThreads, kBytes, stream>>>(
        reinterpret_cast<const bf16*>(p.q), reinterpret_cast<const bf16*>(p.k),
        reinterpret_cast<const bf16*>(p.w), p.g, p.dht,
        reinterpret_cast<const bf16*>(p.do_tm), reinterpret_cast<const bf16*>(p.dv_local),
        reinterpret_cast<bf16*>(p.dh), p.dh0, reinterpret_cast<bf16*>(p.dv_new), p.scale,
        p.heads, p.seq, p.chunk_token, p.chunk_rows, p.chunk_offsets, p.nt, p.docs);
    ASTRAI_LAUNCH_CHECK();
}

template <int BV>
void launch_bwd_dhu_tpl(const BwdDhuParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_bwd_dhu_impl<BV, true>(p, stream);
    else
        launch_bwd_dhu_impl<BV, false>(p, stream);
}

void launch_gdn_bwd_dhu(const BwdDhuParams& p, cudaStream_t stream) {
    const int bh = p.batch * p.heads * p.docs;
    const int bv = bh >= 32 ? 64 : (bh >= 16 ? 32 : 16);
    if (bv == 16)
        launch_bwd_dhu_tpl<16>(p, stream);
    else if (bv == 32)
        launch_bwd_dhu_tpl<32>(p, stream);
    else
        launch_bwd_dhu_tpl<64>(p, stream);
}

template <bool Packed>
void launch_bwd_dqkwg_impl(const BwdDqkwgParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(bwd_dqkwg_kernel<Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kDqkwgSharedBytes));
        configured = true;
    }
    bwd_dqkwg_kernel<Packed>
        <<<dim3(p.nt, p.batch * p.heads, 2), kThreads, kDqkwgSharedBytes, stream>>>(
            reinterpret_cast<const bf16*>(p.q), reinterpret_cast<const bf16*>(p.k),
            reinterpret_cast<const bf16*>(p.v_new), reinterpret_cast<const bf16*>(p.w), p.g,
            reinterpret_cast<const bf16*>(p.h), reinterpret_cast<const bf16*>(p.dh),
            reinterpret_cast<const bf16*>(p.do_tm), reinterpret_cast<const bf16*>(p.dv),
            reinterpret_cast<bf16*>(p.dq), reinterpret_cast<bf16*>(p.dk),
            reinterpret_cast<bf16*>(p.dw), p.dg, p.scale, p.batch, p.heads, p.seq,
            p.chunk_token, p.chunk_rows, p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_bwd_dqkwg(const BwdDqkwgParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_bwd_dqkwg_impl<true>(p, stream);
    else
        launch_bwd_dqkwg_impl<false>(p, stream);
}

template <bool Packed>
void launch_wy_bwd_impl(const WyBwdParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(wy_bwd_kernel<Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kWyBwdSharedBytes));
        configured = true;
    }
    wy_bwd_kernel<Packed>
        <<<dim3(p.nt, p.batch * p.heads), kThreads, kWyBwdSharedBytes, stream>>>(
            reinterpret_cast<const bf16*>(p.k), reinterpret_cast<const bf16*>(p.v), p.beta,
            p.g, reinterpret_cast<const bf16*>(p.aw), reinterpret_cast<const bf16*>(p.au),
            reinterpret_cast<const bf16*>(p.dw), reinterpret_cast<const bf16*>(p.du),
            reinterpret_cast<bf16*>(p.dk), reinterpret_cast<bf16*>(p.dv), p.dbeta, p.dg,
            p.heads, p.seq, p.chunk_token, p.chunk_rows, p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_wy_bwd(const WyBwdParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_wy_bwd_impl<true>(p, stream);
    else
        launch_wy_bwd_impl<false>(p, stream);
}

template <bool Packed>
void launch_bwd_prep_impl(const BwdPrepParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(bwd_prep_kernel<Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kPrepSharedBytes));
        configured = true;
    }
    bwd_prep_kernel<Packed>
        <<<dim3(p.nt, p.batch * p.heads), kThreads, kPrepSharedBytes, stream>>>(
            reinterpret_cast<const bf16*>(p.q), reinterpret_cast<const bf16*>(p.k),
            reinterpret_cast<const bf16*>(p.v), reinterpret_cast<const bf16*>(p.dq),
            reinterpret_cast<const bf16*>(p.dk), reinterpret_cast<const bf16*>(p.dv),
            reinterpret_cast<bf16*>(p.dq_out), reinterpret_cast<bf16*>(p.dk_out),
            reinterpret_cast<bf16*>(p.dv_out), p.q_batch_stride, p.k_batch_stride,
            p.v_batch_stride, p.dq_batch_stride, p.dk_batch_stride, p.dv_batch_stride,
            p.heads, p.seq, p.eps, p.chunk_token, p.chunk_rows, p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_bwd_prep(const BwdPrepParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_bwd_prep_impl<true>(p, stream);
    else
        launch_bwd_prep_impl<false>(p, stream);
}

template <bool Packed>
void launch_bwd_gates_impl(const BwdGatesParams& p, cudaStream_t stream) {
    bwd_gates_kernel<Packed>
        <<<dim3(p.nt, p.batch * p.heads), 64, kChunk * sizeof(float), stream>>>(
            p.dg_part, p.dbeta, p.dg_out, p.dbeta_out, p.batch, p.heads, p.seq,
            p.chunk_token, p.chunk_rows, p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_bwd_gates(const BwdGatesParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_bwd_gates_impl<true>(p, stream);
    else
        launch_bwd_gates_impl<false>(p, stream);
}

} // namespace astrai::gdn
