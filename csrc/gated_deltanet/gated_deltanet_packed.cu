/*
 * Packed (cu_seqlens) GDN metadata and preparation kernels.
 *
 * The metadata kernel turns device-side cu_seqlens into per-document chunk
 * prefixes and an upper-bound chunk table.  The prep kernels transpose/normalize
 * packed tokens and scan chunk-local gates without a rectangular padding.
 */

#include <api/native/gated_deltanet.h>
#include "gdn_chunk_view.cuh"
#include <utils/launch.cuh>

#include <algorithm>

namespace astrai::gdn {
namespace {

constexpr int kDim = kHeadDim;
constexpr int kPrepThreads = 256;
constexpr int kTile = kChunk;
constexpr int kQuarters = 4;
constexpr int kPitch = kTile + 2;

__global__ void packed_meta_kernel(const int* __restrict__ cu,
                                   int* __restrict__ chunk_offsets,
                                   int* __restrict__ chunk_token,
                                   int* __restrict__ chunk_rows,
                                   int docs,
                                   int nt,
                                   int total_tokens) {
    if (threadIdx.x == 0) {
        int acc = 0;
        chunk_offsets[0] = 0;
        for (int d = 0; d < docs; ++d) {
            int start = max(0, min(total_tokens, cu[d]));
            int end = max(start, min(total_tokens, cu[d + 1]));
            acc += (end - start + kChunk - 1) / kChunk;
            chunk_offsets[d + 1] = acc;
        }
    }
    __syncthreads();
    const int total = chunk_offsets[docs];
    for (int g = threadIdx.x; g < nt; g += blockDim.x) {
        if (g >= total) {
            chunk_token[g] = 0;
            chunk_rows[g] = 0;
            continue;
        }
        int lo = 0;
        int hi = docs;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (chunk_offsets[mid] <= g)
                lo = mid;
            else
                hi = mid;
        }
        const int doc = lo;
        const int local = g - chunk_offsets[doc];
        const int start = max(0, min(total_tokens, cu[doc]));
        const int end = max(start, min(total_tokens, cu[doc + 1]));
        const int tok = start + local * kChunk;
        chunk_token[g] = tok;
        chunk_rows[g] = max(0, min(kChunk, end - tok));
    }
}

constexpr int kPackedPrepSharedBytes =
    3 * kDim * kPitch * static_cast<int>(sizeof(bf16)) +
    (2 * kQuarters * kTile + 2 * kTile) * static_cast<int>(sizeof(float));

__global__ void __launch_bounds__(kPrepThreads) packed_prep_qkv_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16* __restrict__ q_out,
    bf16* __restrict__ k_out,
    bf16* __restrict__ v_out,
    int64_t q_batch_stride,
    int64_t k_batch_stride,
    int64_t v_batch_stride,
    const int* __restrict__ chunk_token,
    const int* __restrict__ chunk_rows,
    int heads,
    int seq,
    float eps) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const ChunkView view = load_chunk_view<true>(c, chunk_token, chunk_rows);
    if (view.rows == 0) return;
    const int h = bh % heads;
    const int b = bh / heads;
    const int rows = view.rows;
    const int tid = threadIdx.x;

    extern __shared__ __align__(16) char smem[];
    auto* q_s = reinterpret_cast<bf16*>(smem);
    auto* k_s = q_s + kDim * kPitch;
    auto* v_s = k_s + kDim * kPitch;
    auto* partial_q = reinterpret_cast<float*>(v_s + kDim * kPitch);
    auto* partial_k = partial_q + kQuarters * kTile;
    auto* scale_q = partial_k + kQuarters * kTile;
    auto* scale_k = scale_q + kTile;

    const int64_t q_row = static_cast<int64_t>(b) * q_batch_stride + h * kDim * seq;
    const int64_t k_row = static_cast<int64_t>(b) * k_batch_stride + h * kDim * seq;
    const int64_t v_row = static_cast<int64_t>(b) * v_batch_stride + h * kDim * seq;
    for (int idx = tid; idx < kTile * kDim; idx += kPrepThreads) {
        const int j = idx & (kTile - 1);
        const int d = idx >> 6;
        const int64_t off = static_cast<int64_t>(d) * seq + view.token0 + j;
        if (j < rows) {
            q_s[d * kPitch + j] = q[q_row + off];
            k_s[d * kPitch + j] = k[k_row + off];
            v_s[d * kPitch + j] = v[v_row + off];
        } else {
            q_s[d * kPitch + j] = to_bf16(0.0f);
            k_s[d * kPitch + j] = to_bf16(0.0f);
            v_s[d * kPitch + j] = to_bf16(0.0f);
        }
    }
    __syncthreads();

    const int col = tid % kTile;
    const int quarter = tid / kTile;
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    constexpr int kRowsPerQuarter = kDim / kQuarters;
#pragma unroll
    for (int r = 0; r < kRowsPerQuarter; ++r) {
        const int row = quarter * kRowsPerQuarter + r;
        const float qv = to_f32(q_s[row * kPitch + col]);
        const float kv = to_f32(k_s[row * kPitch + col]);
        q_sum = fmaf(qv, qv, q_sum);
        k_sum = fmaf(kv, kv, k_sum);
    }
    partial_q[quarter * kTile + col] = q_sum;
    partial_k[quarter * kTile + col] = k_sum;
    __syncthreads();
    if (tid < kTile) {
        float qs = 0.0f;
        float ks = 0.0f;
#pragma unroll
        for (int r = 0; r < kQuarters; ++r) {
            qs += partial_q[r * kTile + tid];
            ks += partial_k[r * kTile + tid];
        }
        scale_q[tid] = rsqrtf(qs + eps);
        scale_k[tid] = rsqrtf(ks + eps);
    }
    __syncthreads();

    const int out_d = tid % kDim;
    const int64_t out = ((static_cast<int64_t>(b) * heads + h) * seq + view.token0) * kDim;
#pragma unroll
    for (int j = tid / kDim; j < kTile; j += kPrepThreads / kDim) {
        if (j >= rows) break;
        const int64_t off = out + static_cast<int64_t>(j) * kDim + out_d;
        q_out[off] = to_bf16(to_f32(q_s[out_d * kPitch + j]) * scale_q[j]);
        k_out[off] = to_bf16(to_f32(k_s[out_d * kPitch + j]) * scale_k[j]);
        v_out[off] = v_s[out_d * kPitch + j];
    }
}

__global__ void __launch_bounds__(64) packed_prep_gates_kernel(
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const int* __restrict__ chunk_token,
    const int* __restrict__ chunk_rows,
    int heads,
    int seq) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const ChunkView view = load_chunk_view<true>(c, chunk_token, chunk_rows);
    if (view.rows == 0) return;
    const int h = bh % heads;
    const int b = bh / heads;
    const int tid = threadIdx.x;
    const int rows = view.rows;
    extern __shared__ float scan[];
    const int64_t in_base = (static_cast<int64_t>(b) * seq + view.token0);
    float gv = 0.0f;
    if (tid < rows) gv = g[(in_base + tid) * heads + h];
    scan[tid] = gv;
    __syncthreads();
    for (int step = 1; step < kChunk; step <<= 1) {
        const float other = tid >= step ? scan[tid - step] : 0.0f;
        __syncthreads();
        scan[tid] += other;
        __syncthreads();
    }
    const int64_t out = ((static_cast<int64_t>(b) * heads + h) * seq + view.token0) + tid;
    if (tid < rows) {
        g_out[out] = scan[tid];
        beta_out[out] = beta[(in_base + tid) * heads + h];
    }
}

} // namespace

void launch_gdn_packed_meta(const PackedMetaParams& p, cudaStream_t stream) {
    packed_meta_kernel<<<1, 256, 0, stream>>>(
        p.cu_seqlens, p.chunk_offsets, p.chunk_token, p.chunk_rows, p.docs, p.nt,
        p.total_tokens);
    ASTRAI_LAUNCH_CHECK();
}

void launch_gdn_packed_prep(const PackedPrepParams& p, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        ASTRAI_CUDA_CHECK(cudaFuncSetAttribute(packed_prep_qkv_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kPackedPrepSharedBytes));
        configured = true;
    }
    packed_prep_qkv_kernel<<<dim3(p.nt, p.batch * p.heads), kPrepThreads,
                             kPackedPrepSharedBytes, stream>>>(
        reinterpret_cast<const bf16*>(p.q), reinterpret_cast<const bf16*>(p.k),
        reinterpret_cast<const bf16*>(p.v), reinterpret_cast<bf16*>(p.qh),
        reinterpret_cast<bf16*>(p.kh), reinterpret_cast<bf16*>(p.vh), p.q_batch_stride,
        p.k_batch_stride, p.v_batch_stride, p.chunk_token, p.chunk_rows, p.heads, p.seq,
        p.eps);
    ASTRAI_LAUNCH_CHECK();
    packed_prep_gates_kernel<<<dim3(p.nt, p.batch * p.heads), 64,
                               kChunk * sizeof(float), stream>>>(
        p.g, p.beta, p.gh, p.beta_h, p.chunk_token, p.chunk_rows, p.heads, p.seq);
    ASTRAI_LAUNCH_CHECK();
}

} // namespace astrai::gdn
