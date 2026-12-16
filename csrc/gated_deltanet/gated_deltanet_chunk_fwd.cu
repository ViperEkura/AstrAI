/*
 * Chunked Gated DeltaNet forward kernels (pure CUDA, zero Torch headers).
 *
 * The forward pass is the four-stage WY-transform chunk algorithm:
 *   wy_fwd   WY representation: A=beta*K*K^T (ungated and gated), invert
 *            (I+A) per 64-token chunk, then w=Aw*(beta*K), u=Au*(beta*V)
 *   fwd_h    sequential chunk recurrence: v_new=u-w'*h, h'=e^G*h+K'^T*v_new
 *   fwd_o    output: o = scale*(q'*h + A_fwd*v_new)
 *
 * Inputs are head-major [B, H, T, 128] bf16 with fp32 gates; the output is
 * token-major [B, T, H, 128] bf16, the layout the layer consumes.
 */

#include <api/native/gated_deltanet.h>
#include "gdn_mma.cuh"
#include "gdn_chunk_view.cuh"

#include <utils/launch.cuh>

#include <limits>

namespace astrai::gdn {
namespace {

constexpr int kDim = kHeadDim;
constexpr int kThreads = 128;

// ---------------------------------------------------------------- wy_fwd

constexpr int kWySharedBytes =
    kChunk * kStride128 * static_cast<int>(sizeof(bf16)) + // sK / sInvA alias
    2 * kChunk * kStrideF64 * static_cast<int>(sizeof(float)) + // sA, sAg
    kChunk * kStrideF64 * static_cast<int>(sizeof(float)) + // sInvAg
    2 * kChunk * static_cast<int>(sizeof(float)); // sG, sBeta

// Solve (I + A)^-1 for the strictly lower A in `src` (fp32, padded stride) into
// `dst` (fp32, padded stride).  One thread owns one column: the columns of a
// triangular inverse are independent, and 64 threads cover the matrix.
__device__ __forceinline__ void solve_unit_lower(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int j) {
    dst[j * kStrideF64 + j] = 1.0f;
    for (int i = j + 1; i < kChunk; ++i) {
        float sum = 0.0f;
        const float* a_row = src + i * kStrideF64;
        for (int k = j; k < i; ++k)
            sum += a_row[k] * dst[k * kStrideF64 + j];
        dst[i * kStrideF64 + j] = -sum;
    }
}

template <bool Packed>
__global__ void __launch_bounds__(kThreads) wy_fwd_kernel(const bf16* __restrict__ k,
                                                          const float* __restrict__ g,
                                                          const float* __restrict__ beta,
                                                          bf16* __restrict__ aw,
                                                          bf16* __restrict__ au,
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

    extern __shared__ __align__(16) char smem_raw[];
    bf16* sK = reinterpret_cast<bf16*>(smem_raw);
    float* sA = reinterpret_cast<float*>(sK + kChunk * kStride128);
    float* sAg = sA + kChunk * kStrideF64;
    float* sInvAg = sAg + kChunk * kStrideF64;
    float* sG = sInvAg + kChunk * kStrideF64;
    float* sBeta = sG + kChunk;
    // The ungated inverse aliases sK: it is only written after A was formed.
    float* sInvA = reinterpret_cast<float*>(sK);

    const int64_t token_base = (int64_t)bh * seq + view.token0;
    const bf16* k_chunk = k + token_base * kDim;
    for (int i = tid; i < kChunk * (kDim / 8); i += kThreads) {
        const int row = i / (kDim / 8);
        const int col = (i % (kDim / 8)) * 8;
        uint4 pack = make_uint4(0u, 0u, 0u, 0u);
        if (row < rows)
            pack = *reinterpret_cast<const uint4*>(k_chunk + row * kDim + col);
        *reinterpret_cast<uint4*>(sK + row * kStride128 + col) = pack;
    }
    if (tid < kChunk) {
        sG[tid] = load_gate_value(g, token_base, tid, rows);
        sBeta[tid] = load_beta_value(beta, token_base, tid, rows);
    }
    __syncthreads();

    // A = (beta_i K_i) @ K_j^T, strictly lower.  Each warp owns 16 rows.
    const int row = warp * 16;
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    }
    for (int ks = 0; ks < kDim; ks += 16) {
        unsigned a[4];
        // Apply beta per row once, reusing the scaled fragment across columns.
        {
            const int gid = lane >> 2;
            const float b0 = sBeta[row + gid];
            const float b1 = sBeta[row + gid + 8];
            const int off = ks + 2 * (lane & 3);
            float2 v0 = unpack2(ldu(sK + (row + gid) * kStride128 + off));
            float2 v1 = unpack2(ldu(sK + (row + gid + 8) * kStride128 + off));
            float2 v2 = unpack2(ldu(sK + (row + gid) * kStride128 + off + 8));
            float2 v3 = unpack2(ldu(sK + (row + gid + 8) * kStride128 + off + 8));
            a[0] = pack2f(v0.x * b0, v0.y * b0);
            a[1] = pack2f(v1.x * b1, v1.y * b1);
            a[2] = pack2f(v2.x * b0, v2.y * b0);
            a[3] = pack2f(v3.x * b1, v3.y * b1);
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            unsigned bfr[2];
            ld_bt(bfr, sK, kStride128, n * 8, ks, lane);
            mma_acc(acc[n], a, bfr);
        }
    }

    // Mask to the strictly lower triangle and form the gated copy.
    const int r0 = c_row0(row, lane);
    const int r1 = c_row1(row, lane);
    const float g_r0 = sG[r0];
    const float g_r1 = sG[r1];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int j0 = c_col(n * 8, lane);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int j = j0 + e;
            const float v0 = r0 > j ? acc[n][e] : 0.0f;
            const float v1 = r1 > j ? acc[n][2 + e] : 0.0f;
            sA[r0 * kStrideF64 + j] = v0;
            sA[r1 * kStrideF64 + j] = v1;
            sAg[r0 * kStrideF64 + j] = r0 > j ? v0 * __expf(g_r0 - sG[j]) : 0.0f;
            sAg[r1 * kStrideF64 + j] = r1 > j ? v1 * __expf(g_r1 - sG[j]) : 0.0f;
        }
    }
    __syncthreads();

    // Invert both unit lower factors.  sK is no longer needed; sInvA reuses it.
    const int j = tid & 63;
    if (tid < 64) {
        solve_unit_lower(sA, sInvA, j);
    } else {
        solve_unit_lower(sAg, sInvAg, j);
    }
    __syncthreads();

    const int64_t out_base = ((int64_t)bh * nt + c) * kChunk * kChunk;
    for (int idx = tid; idx < kChunk * kChunk; idx += kThreads) {
        const int i = idx >> 6;
        const int jj = idx & 63;
        const float va = i >= jj ? (i == jj ? 1.0f : sInvA[i * kStrideF64 + jj]) : 0.0f;
        const float vag = i >= jj ? (i == jj ? 1.0f : sInvAg[i * kStrideF64 + jj]) : 0.0f;
        aw[out_base + idx] = to_bf16(va);
        au[out_base + idx] = to_bf16(vag);
    }
}

// ---------------------------------------------------------------- wu_fwd

constexpr int kWuSharedBytes = 2 * kChunk * kStride128 * static_cast<int>(sizeof(bf16)) +
                               2 * kChunk * kStride64 * static_cast<int>(sizeof(bf16)) +
                               kChunk * static_cast<int>(sizeof(float));

template <bool Packed>
__global__ void __launch_bounds__(kThreads) wu_fwd_kernel(const bf16* __restrict__ k,
                                                          const bf16* __restrict__ v,
                                                          const float* __restrict__ beta,
                                                          const bf16* __restrict__ aw,
                                                          const bf16* __restrict__ au,
                                                          bf16* __restrict__ w,
                                                          bf16* __restrict__ u,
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

    extern __shared__ __align__(16) char smem_raw[];
    bf16* sK = reinterpret_cast<bf16*>(smem_raw);
    bf16* sV = sK + kChunk * kStride128;
    bf16* sAw = sV + kChunk * kStride128;
    bf16* sAu = sAw + kChunk * kStride64;
    float* sBeta = reinterpret_cast<float*>(sAu + kChunk * kStride64);

    const int64_t token0 = (int64_t)bh * seq + view.token0;
    const bf16* k_chunk = k + token0 * kDim;
    const bf16* v_chunk = v + token0 * kDim;
    for (int i = tid; i < kChunk * (kDim / 8); i += kThreads) {
        const int row = i / (kDim / 8);
        const int col = (i % (kDim / 8)) * 8;
        uint4 kp = make_uint4(0u, 0u, 0u, 0u), vp = make_uint4(0u, 0u, 0u, 0u);
        if (row < rows) {
            kp = *reinterpret_cast<const uint4*>(k_chunk + row * kDim + col);
            vp = *reinterpret_cast<const uint4*>(v_chunk + row * kDim + col);
        }
        *reinterpret_cast<uint4*>(sK + row * kStride128 + col) = kp;
        *reinterpret_cast<uint4*>(sV + row * kStride128 + col) = vp;
    }
    const int64_t aw_base = ((int64_t)bh * nt + c) * kChunk * kChunk;
    for (int i = tid; i < kChunk * kChunk / 8; i += kThreads) {
        const int row = i / (kChunk / 8);
        const int col = (i % (kChunk / 8)) * 8;
        *reinterpret_cast<uint4*>(sAw + row * kStride64 + col) =
            *reinterpret_cast<const uint4*>(aw + aw_base + row * kChunk + col);
        *reinterpret_cast<uint4*>(sAu + row * kStride64 + col) =
            *reinterpret_cast<const uint4*>(au + aw_base + row * kChunk + col);
    }
    if (tid < kChunk) sBeta[tid] = load_beta_value(beta, token0, tid, rows);
    __syncthreads();

    const int row = warp * 16;
    float acc[16][4];
    // w = Aw @ (beta * k)
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    for (int ks = 0; ks < kChunk; ks += 16) {
        unsigned a[4];
        ld_a(a, sAw, kStride64, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            unsigned bfr[2];
            ld_b_row_beta(bfr, sK, kStride128, ks, n * 8, lane, sBeta);
            mma_acc(acc[n], a, bfr);
        }
    }
    bf16* w_chunk = w + token0 * kDim;
#pragma unroll
    for (int n = 0; n < 16; ++n)
        st_c_bf16_rows(acc[n], w_chunk, kDim, row, n * 8, lane, rows);

    // u = Au @ (beta * v)
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    for (int ks = 0; ks < kChunk; ks += 16) {
        unsigned a[4];
        ld_a(a, sAu, kStride64, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            unsigned bfr[2];
            ld_b_row_beta(bfr, sV, kStride128, ks, n * 8, lane, sBeta);
            mma_acc(acc[n], a, bfr);
        }
    }
    bf16* u_chunk = u + token0 * kDim;
#pragma unroll
    for (int n = 0; n < 16; ++n)
        st_c_bf16_rows(acc[n], u_chunk, kDim, row, n * 8, lane, rows);
}

// ---------------------------------------------------------------- fwd_h

template <int BV>
constexpr int fwd_h_shared_bytes() {
    constexpr int kSF = BV + 4;   // fp32 state slice stride
    constexpr int kSB = BV + 8;   // bf16 value slice stride
    return kDim * kSF * static_cast<int>(sizeof(float)) +
           kChunk * kStride128 * static_cast<int>(sizeof(bf16)) +
           kChunk * kSB * static_cast<int>(sizeof(bf16)) +
           2 * kChunk * static_cast<int>(sizeof(float));
}

template <int BV, bool Packed>
__global__ void __launch_bounds__(kThreads) fwd_h_kernel(const bf16* __restrict__ k,
                                                         const bf16* __restrict__ w,
                                                         const bf16* __restrict__ u,
                                                         const float* __restrict__ g,
                                                         const float* __restrict__ h0,
                                                         float* __restrict__ ht,
                                                         bf16* __restrict__ h_out,
                                                         bf16* __restrict__ v_new,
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
    const int h = bh_state % heads;
    const int bd = bh_state / heads;
    const int doc = bd % docs;
    const int b = bd / docs;
    const int bh = b * heads + h;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    extern __shared__ __align__(16) char smem_raw[];
    float* sH = reinterpret_cast<float*>(smem_raw);
    bf16* sW = reinterpret_cast<bf16*>(sH + kDim * kSF);
    bf16* sVn = sW + kChunk * kStride128;
    float* sExpW = reinterpret_cast<float*>(sVn + kChunk * kSB);
    float* sExpK = sExpW + kChunk;
    bf16* sKt = sW;  // the k^T tile reuses the finished w staging buffer

    for (int idx = tid; idx < kDim * (BV / 4); idx += kThreads) {
        const int kk = idx / (BV / 4);
        const int col = (idx % (BV / 4)) * 4;
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (h0 != nullptr)
            val = *reinterpret_cast<const float4*>(
                h0 + ((int64_t)bh_state * kDim + kk) * kDim + v0 + col);
        *reinterpret_cast<float4*>(sH + kk * kSF + col) = val;
    }
    __syncthreads();

    const int c_begin = Packed ? chunk_offsets[doc] : 0;
    const int c_end = Packed ? chunk_offsets[doc + 1] : nt;
    for (int c = c_begin; c < c_end; ++c) {
        const ChunkView view = load_chunk_view<Packed>(c, chunk_token, chunk_rows);
        const int rows = Packed ? view.rows : kChunk;
        const int64_t token0 = (int64_t)bh * seq + view.token0;
        const int64_t hbase = ((int64_t)bh * nt + c) * kDim * kDim;
        for (int idx = tid; idx < kDim * (BV / 8); idx += kThreads) {
            const int kk = idx / (BV / 8);
            const int col = (idx % (BV / 8)) * 8;
            float* src = sH + kk * kSF + col;
            uint4 out;
            out.x = pack2f(src[0], src[1]);
            out.y = pack2f(src[2], src[3]);
            out.z = pack2f(src[4], src[5]);
            out.w = pack2f(src[6], src[7]);
            *reinterpret_cast<uint4*>(h_out + hbase + kk * kDim + v0 + col) = out;
        }
        if (tid < kChunk) {
            const float gv = load_gate_value(g, token0, tid, rows);
            const float glast = load_gate_value(g, token0, kChunk - 1, rows);
            sExpW[tid] = __expf(gv);
            sExpK[tid] = __expf(glast - gv);
        }
        __syncthreads();
        const float e_last = sExpW[kChunk - 1];

        const bf16* w_chunk = w + token0 * kDim;
        for (int idx = tid; idx < kChunk * (kDim / 8); idx += kThreads) {
            const int row = idx / (kDim / 8);
            const int col = (idx % (kDim / 8)) * 8;
            uint4 pack = make_uint4(0u, 0u, 0u, 0u);
            if (row < rows)
                pack = *reinterpret_cast<const uint4*>(w_chunk + row * kDim + col);
            const float sc = sExpW[row];
            uint4 out;
            const float2 f0 = unpack2(pack.x);
            const float2 f1 = unpack2(pack.y);
            const float2 f2 = unpack2(pack.z);
            const float2 f3 = unpack2(pack.w);
            out.x = pack2f(f0.x * sc, f0.y * sc);
            out.y = pack2f(f1.x * sc, f1.y * sc);
            out.z = pack2f(f2.x * sc, f2.y * sc);
            out.w = pack2f(f3.x * sc, f3.y * sc);
            *reinterpret_cast<uint4*>(sW + row * kStride128 + col) = out;
        }
        const bf16* u_chunk = u + token0 * kDim;
        bf16* vn_chunk = v_new + token0 * kDim;
        for (int idx = tid; idx < kChunk * (BV / 8); idx += kThreads) {
            const int row = idx / (BV / 8);
            const int col = (idx % (BV / 8)) * 8;
            uint4 pack = make_uint4(0u, 0u, 0u, 0u);
            if (row < rows)
                pack = *reinterpret_cast<const uint4*>(u_chunk + row * kDim + v0 + col);
            *reinterpret_cast<uint4*>(sVn + row * kSB + col) = pack;
        }
        __syncthreads();

        // v_new = u - (w * e^G) @ h
        const int row = warp * 16;
        float acc[kN][4];
#pragma unroll
        for (int n = 0; n < kN; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        for (int ks = 0; ks < kDim; ks += 16) {
            unsigned a[4];
            ld_a(a, sW, kStride128, row, ks, lane);
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                unsigned bfr[2];
                ld_b_row_f32(bfr, sH, kSF, ks, n * 8, lane);
                mma_acc(acc[n], a, bfr);
            }
        }
        const int r0 = row + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            const int col = n * 8 + 2 * t4;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = v0 + col + e;
                const float un0 = to_f32(sVn[r0 * kSB + col + e]);
                const float un1 = to_f32(sVn[r1 * kSB + col + e]);
                const bf16 vn0 = to_bf16(un0 - acc[n][e]);
                const bf16 vn1 = to_bf16(un1 - acc[n][2 + e]);
                sVn[r0 * kSB + col + e] = vn0;
                sVn[r1 * kSB + col + e] = vn1;
                if (r0 < rows) vn_chunk[r0 * kDim + j] = vn0;
                if (r1 < rows) vn_chunk[r1 * kDim + j] = vn1;
            }
        }
        __syncthreads();

        // k_scaled^T for the state update; columns are the 64 chunk tokens.
        const bf16* k_chunk = k + token0 * kDim;
        const int d = tid;
#pragma unroll 4
        for (int t = 0; t < kChunk; ++t) {
            const float kv = t < rows ? to_f32(k_chunk[t * kDim + d]) : 0.0f;
            sKt[d * kST + t] = to_bf16(kv * sExpK[t]);
        }
        __syncthreads();

        // h' = e_last * h + k_scaled^T @ v_new
        float acc2[2][kN][4];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
            for (int n = 0; n < kN; ++n)
                acc2[rr][n][0] = acc2[rr][n][1] = acc2[rr][n][2] = acc2[rr][n][3] = 0.0f;
        for (int ks = 0; ks < kChunk; ks += 16) {
            unsigned a[2][4];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr)
                ld_a(a[rr], sKt, kST, warp * 32 + rr * 16, ks, lane);
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                unsigned bfr[2];
                ld_b_row(bfr, sVn, kSB, ks, n * 8, lane);
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) mma_acc(acc2[rr][n], a[rr], bfr);
            }
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int rbase = warp * 32 + rr * 16;
            const int rr0 = c_row0(rbase, lane);
            const int rr1 = c_row1(rbase, lane);
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                const int col = n * 8 + 2 * t4;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    sH[rr0 * kSF + col + e] =
                        e_last * sH[rr0 * kSF + col + e] + acc2[rr][n][e];
                    sH[rr1 * kSF + col + e] =
                        e_last * sH[rr1 * kSF + col + e] + acc2[rr][n][2 + e];
                }
            }
        }
        __syncthreads();
    }

    if (ht != nullptr) {
        for (int idx = tid; idx < kDim * (BV / 4); idx += kThreads) {
            const int kk = idx / (BV / 4);
            const int col = (idx % (BV / 4)) * 4;
            *reinterpret_cast<float4*>(
                ht + ((int64_t)bh_state * kDim + kk) * kDim + v0 + col) =
                *reinterpret_cast<const float4*>(sH + kk * kSF + col);
        }
    }
}

// ---------------------------------------------------------------- fwd_o

constexpr int kFwdOSharedBytes = kChunk * kStride128 * static_cast<int>(sizeof(bf16)) +
                                 kChunk * kStride128 * static_cast<int>(sizeof(bf16)) +
                                 kChunk * kStride64 * static_cast<int>(sizeof(bf16)) +
                                 kDim * kStride128 * static_cast<int>(sizeof(bf16)) +
                                 kChunk * static_cast<int>(sizeof(float));

template <bool Packed>
__global__ void __launch_bounds__(kThreads) fwd_o_kernel(const bf16* __restrict__ q,
                                                         const bf16* __restrict__ k,
                                                         const bf16* __restrict__ v_new,
                                                         const bf16* __restrict__ h,
                                                         const float* __restrict__ g,
                                                         bf16* __restrict__ o,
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

    extern __shared__ __align__(16) char smem_raw[];
    bf16* sQ = reinterpret_cast<bf16*>(smem_raw);
    bf16* sK = sQ + kChunk * kStride128;
    bf16* sA = sK + kChunk * kStride128;
    bf16* sH = sA + kChunk * kStride64;
    float* sG = reinterpret_cast<float*>(sH + kDim * kStride128);

    const int64_t token0 = (int64_t)bh * seq + view.token0;
    const bf16* q_chunk = q + token0 * kDim;
    const bf16* k_chunk = k + token0 * kDim;
    for (int i = tid; i < kChunk * (kDim / 8); i += kThreads) {
        const int row = i / (kDim / 8);
        const int col = (i % (kDim / 8)) * 8;
        uint4 qp = make_uint4(0u, 0u, 0u, 0u), kp = make_uint4(0u, 0u, 0u, 0u);
        if (row < rows) {
            qp = *reinterpret_cast<const uint4*>(q_chunk + row * kDim + col);
            kp = *reinterpret_cast<const uint4*>(k_chunk + row * kDim + col);
        }
        *reinterpret_cast<uint4*>(sQ + row * kStride128 + col) = qp;
        *reinterpret_cast<uint4*>(sK + row * kStride128 + col) = kp;
    }
    if (tid < kChunk) sG[tid] = load_gate_value(g, token0, tid, rows);
    __syncthreads();

    // A_fwd = (q k^T) * exp(G_i - G_j), lower inclusive.
    const int row = warp * 16;
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    for (int ks = 0; ks < kDim; ks += 16) {
        unsigned a[4];
        ld_a(a, sQ, kStride128, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            unsigned bfr[2];
            ld_bt(bfr, sK, kStride128, n * 8, ks, lane);
            mma_acc(acc[n], a, bfr);
        }
    }
    const int r0 = c_row0(row, lane);
    const int r1 = c_row1(row, lane);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = n * 8 + 2 * (lane & 3);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int j = col + e;
            const float v0 = r0 >= j ? acc[n][e] * __expf(sG[r0] - sG[j]) : 0.0f;
            const float v1 = r1 >= j ? acc[n][2 + e] * __expf(sG[r1] - sG[j]) : 0.0f;
            sA[r0 * kStride64 + j] = to_bf16(v0);
            sA[r1 * kStride64 + j] = to_bf16(v1);
        }
    }
    __syncthreads();

    // Scale q by exp(G_i) in place for the state read, and stage h / v_new.
    for (int idx = tid; idx < kChunk * kDim; idx += kThreads) {
        const int rr = idx / kDim;
        const int cc = idx % kDim;
        sQ[rr * kStride128 + cc] =
            to_bf16(to_f32(sQ[rr * kStride128 + cc]) * __expf(sG[rr]));
    }
    const bf16* vn_chunk = v_new + token0 * kDim;
    for (int i = tid; i < kChunk * (kDim / 8); i += kThreads) {
        const int rr = i / (kDim / 8);
        const int cc = (i % (kDim / 8)) * 8;
        uint4 vp = make_uint4(0u, 0u, 0u, 0u);
        if (rr < rows)
            vp = *reinterpret_cast<const uint4*>(vn_chunk + rr * kDim + cc);
        *reinterpret_cast<uint4*>(sK + rr * kStride128 + cc) = vp;
    }
    const int64_t hbase = ((int64_t)bh * nt + c) * kDim * kDim;
    for (int i = tid; i < kDim * (kDim / 8); i += kThreads) {
        const int rr = i / (kDim / 8);
        const int cc = (i % (kDim / 8)) * 8;
        *reinterpret_cast<uint4*>(sH + rr * kStride128 + cc) =
            *reinterpret_cast<const uint4*>(h + hbase + rr * kDim + cc);
    }
    __syncthreads();

    float out_acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) out_acc[n][0] = out_acc[n][1] = out_acc[n][2] = out_acc[n][3] = 0.0f;
    // q*e^G @ h
    for (int ks = 0; ks < kDim; ks += 16) {
        unsigned a[4];
        ld_a(a, sQ, kStride128, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            unsigned bfr[2];
            ld_b_row(bfr, sH, kStride128, ks, n * 8, lane);
            mma_acc(out_acc[n], a, bfr);
        }
    }
    // A_fwd @ v_new
    for (int ks = 0; ks < kChunk; ks += 16) {
        unsigned a[4];
        ld_a(a, sA, kStride64, row, ks, lane);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            unsigned bfr[2];
            ld_b_row(bfr, sK, kStride128, ks, n * 8, lane);
            mma_acc(out_acc[n], a, bfr);
        }
    }
    bf16* o_row = o + ((int64_t)b * seq + view.token0) * heads * kDim + hh * kDim;
    const int row_stride = heads * kDim;
#pragma unroll
    for (int n = 0; n < 16; ++n)
        st_c_bf16_scaled_rows(out_acc[n], o_row, row_stride, row, n * 8, lane, scale, rows);
}

} // namespace

template <bool Packed>
void launch_wy_fwd_impl(const WyFwdParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(wy_fwd_kernel<Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kWySharedBytes));
        configured = true;
    }
    const dim3 grid(p.nt, p.batch * p.heads);
    wy_fwd_kernel<Packed><<<grid, kThreads, kWySharedBytes, stream>>>(
        reinterpret_cast<const bf16*>(p.k), p.g, p.beta, reinterpret_cast<bf16*>(p.aw),
        reinterpret_cast<bf16*>(p.au), p.heads, p.seq, p.chunk_token, p.chunk_rows,
        p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_wy_fwd(const WyFwdParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_wy_fwd_impl<true>(p, stream);
    else
        launch_wy_fwd_impl<false>(p, stream);
}

template <bool Packed>
void launch_wu_fwd_impl(const WuFwdParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(wu_fwd_kernel<Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kWuSharedBytes));
        configured = true;
    }
    const dim3 grid(p.nt, p.batch * p.heads);
    wu_fwd_kernel<Packed><<<grid, kThreads, kWuSharedBytes, stream>>>(
        reinterpret_cast<const bf16*>(p.k), reinterpret_cast<const bf16*>(p.v), p.beta,
        reinterpret_cast<const bf16*>(p.aw), reinterpret_cast<const bf16*>(p.au),
        reinterpret_cast<bf16*>(p.w), reinterpret_cast<bf16*>(p.u), p.heads, p.seq,
        p.chunk_token, p.chunk_rows, p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_wu_fwd(const WuFwdParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_wu_fwd_impl<true>(p, stream);
    else
        launch_wu_fwd_impl<false>(p, stream);
}

template <int BV, bool Packed>
void launch_fwd_h_impl(const FwdHParams& p, cudaStream_t stream) {
    constexpr int kBytes = fwd_h_shared_bytes<BV>();
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(fwd_h_kernel<BV, Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kBytes));
        configured = true;
    }
    const dim3 grid(128 / BV, p.batch * p.heads * p.docs);
    fwd_h_kernel<BV, Packed><<<grid, kThreads, kBytes, stream>>>(
        reinterpret_cast<const bf16*>(p.k), reinterpret_cast<const bf16*>(p.w),
        reinterpret_cast<const bf16*>(p.u), p.g, reinterpret_cast<const float*>(p.h0),
        reinterpret_cast<float*>(p.ht), reinterpret_cast<bf16*>(p.h),
        reinterpret_cast<bf16*>(p.v_new), p.heads, p.seq, p.chunk_token, p.chunk_rows,
        p.chunk_offsets, p.nt, p.docs);
    ASTRAI_LAUNCH_CHECK();
}

template <int BV>
void launch_fwd_h_tpl(const FwdHParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_fwd_h_impl<BV, true>(p, stream);
    else
        launch_fwd_h_impl<BV, false>(p, stream);
}

void launch_gdn_fwd_h(const FwdHParams& p, cudaStream_t stream) {
    // Keep about 64 blocks in flight: smaller V tiles give the sequential
    // recurrence enough blocks to fill the GPU, larger ones avoid repeating
    // the per-chunk k/w staging once batch*heads already supplies them.
    const int bh = p.batch * p.heads * p.docs;
    const int bv = bh >= 32 ? 64 : (bh >= 16 ? 32 : 16);
    if (bv == 16)
        launch_fwd_h_tpl<16>(p, stream);
    else if (bv == 32)
        launch_fwd_h_tpl<32>(p, stream);
    else
        launch_fwd_h_tpl<64>(p, stream);
}

template <bool Packed>
void launch_fwd_o_impl(const FwdOParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(fwd_o_kernel<Packed>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kFwdOSharedBytes));
        configured = true;
    }
    const dim3 grid(p.nt, p.batch * p.heads);
    fwd_o_kernel<Packed><<<grid, kThreads, kFwdOSharedBytes, stream>>>(
        reinterpret_cast<const bf16*>(p.q), reinterpret_cast<const bf16*>(p.k),
        reinterpret_cast<const bf16*>(p.v_new), reinterpret_cast<const bf16*>(p.h), p.g,
        reinterpret_cast<bf16*>(p.o), p.scale, p.heads, p.seq, p.chunk_token,
        p.chunk_rows, p.nt);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_fwd_o(const FwdOParams& p, cudaStream_t stream) {
    if (p.chunk_token != nullptr)
        launch_fwd_o_impl<true>(p, stream);
    else
        launch_fwd_o_impl<false>(p, stream);
}

} // namespace astrai::gdn
