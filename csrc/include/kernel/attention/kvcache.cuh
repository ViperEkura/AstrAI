#pragma once
/*
 * GQA/MHA paged KV cache kernels: append, single-token decode, multi-query split-KV,
 * chunked/varlen paged prefill, and split-KV combine (pure CUDA, zero Torch headers).
 *
 * Composes shared attention primitives in the same flat style as mla_decode.cuh:
 *   - KernelTraits, AttentionMma (BF16/FP16 & swizzled FP8 E4M3), store_output_rows (mma.cuh)
 *   - AttentionAccumulator, warp_split_weights, merge_softmax, softmax_step (arith/softmax.cuh)
 *   - SharedTileLayout, SharedFp8Layout, decode_block_n, VisibleKeys, RowMask,
 *     segment_for_tile, ASTRAI_BOOL_SWITCH (common.cuh)
 */

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <api/native/attention.h>
#include <api/native/attention_launch.h>
#include <api/native/dtype.h>
#include <arith/softmax.cuh>
#include <datatype/element.cuh>
#include <kernel/attention/common.cuh>
#include <kernel/attention/mma.cuh>
#include <memory/pipeline.cuh>
#include <utils/define.cuh>
#include <utils/device.cuh>
#include <utils/launch.cuh>

namespace astrai::attention {
namespace kvcache_detail {

constexpr int kAppendThreads = 128;
constexpr int kFp8Vec = 16; // 16-byte cp.async<16> for 1-byte FP8 elements

/* ---- 1. Paged KV addressing, append, and tile loading ---- */

struct PageCtx {
    const int* pages;
    int64_t pool_stride;
    int64_t head_off;
    int page_shift;
};

template <int HeadDim>
DEVICE_FORCEINLINE PageCtx make_page_ctx(const AttentionParams& p, int batch, int kv_head) {
    const int shift = (p.page_size & (p.page_size - 1)) == 0 ? __ffs(p.page_size) - 1 : -1;
    return {p.page_table + static_cast<int64_t>(batch) * p.table_stride,
            static_cast<int64_t>(p.kv_head) * HeadDim, static_cast<int64_t>(kv_head) * HeadDim,
            shift};
}

DEVICE_FORCEINLINE int paged_kv_len(const AttentionParams& p, int batch) {
    int added = p.q_len;
    if (p.cu_seqlens_q) {
        const int begin = p.cu_seqlens_q[batch], end = p.cu_seqlens_q[batch + 1];
        if (begin < 0 || end < begin || end > p.q_len) __trap();
        added = end - begin;
    }
    const int past = p.cache_seqlens[batch];
    if (past < 0 || past > p.kv_len - added) __trap();
    return past + added;
}

DEVICE_FORCEINLINE int
resolve_page_slot(const AttentionParams& p, const PageCtx& c, int kc, bool valid) {
    if (!valid || kc < 0 || kc >= p.kv_len) return -1;
    const int block = c.page_shift >= 0 ? (kc >> c.page_shift) : (kc / p.page_size);
    const int page = c.pages[block];
    if (page < 0 || page >= p.num_pages) __trap();
    return page * p.page_size + (kc - block * p.page_size);
}

template <typename T, int Vec>
__device__ __noinline__ void
load_unaligned_pair(T* dst_k, T* dst_v, const T* src_k, const T* src_v, bool valid) {
    const T zero_t = ElemTrait<T>::from_float(0.0f);
#pragma unroll
    for (int j = 0; j < Vec; ++j) {
        dst_k[j] = valid ? src_k[j] : zero_t;
        dst_v[j] = valid ? src_v[j] : zero_t;
    }
}

/* Vectorized multi-token / varlen append into the paged BF16/FP16/FP8 KV pool. */
template <typename T, bool Fp8> __global__ void append_kv_kernel(AttentionParams p) {
    int batch = static_cast<int>(blockIdx.y);
    int token = static_cast<int>(blockIdx.x);
    int local = token, count = p.q_len;
    if (p.cu_seqlens_q) {
        int lo = 0, hi = p.batch;
        while (lo + 1 < hi) {
            const int mid = lo + ((hi - lo) >> 1);
            if (p.cu_seqlens_q[mid] <= token)
                lo = mid;
            else
                hi = mid;
        }
        batch = lo;
        const int begin = p.cu_seqlens_q[batch], end = p.cu_seqlens_q[batch + 1];
        if (begin < 0 || begin > token || token >= end || end > p.q_len) __trap();
        local = token - begin;
        count = end - begin;
    } else {
        token += batch * count;
    }
    const int past = p.cache_seqlens[batch];
    if (past < 0 || past > p.kv_len - count) __trap();
    const int pos = past + local;
    const int page = p.page_table[static_cast<int64_t>(batch) * p.table_stride + pos / p.page_size];
    if (page < 0 || page >= p.num_pages) __trap();
    const int64_t slot = static_cast<int64_t>(page) * p.page_size + pos % p.page_size;
    const int total = p.kv_head * p.head_dim;
    const T* nk = static_cast<const T*>(p.new_k_ptr) +
                  static_cast<int64_t>(token) * p.new_kv_token_stride;
    const T* nv = static_cast<const T*>(p.new_v_ptr) +
                  static_cast<int64_t>(token) * p.new_kv_token_stride;
    const int64_t dst_base = slot * total;

    if (p.new_kv_h_stride == p.head_dim && (total & 7) == 0 && ptr_aligned_16(nk) &&
        ptr_aligned_16(nv)) {
        if constexpr (!Fp8) {
            auto* dk = reinterpret_cast<uint4*>(static_cast<T*>(const_cast<void*>(p.k_ptr)) +
                                                dst_base);
            auto* dv = reinterpret_cast<uint4*>(static_cast<T*>(const_cast<void*>(p.v_ptr)) +
                                                dst_base);
            const auto* sk = reinterpret_cast<const uint4*>(nk);
            const auto* sv = reinterpret_cast<const uint4*>(nv);
            for (int i = static_cast<int>(threadIdx.x); i < (total >> 3); i += blockDim.x) {
                dk[i] = sk[i];
                dv[i] = sv[i];
            }
            return;
        } else {
            auto* dk = reinterpret_cast<uint2*>(
                static_cast<__nv_fp8_e4m3*>(const_cast<void*>(p.k_ptr)) + dst_base);
            auto* dv = reinterpret_cast<uint2*>(
                static_cast<__nv_fp8_e4m3*>(const_cast<void*>(p.v_ptr)) + dst_base);
            for (int i = static_cast<int>(threadIdx.x); i < (total >> 3); i += blockDim.x) {
                alignas(8) uint8_t qk[8], qv[8];
                const T* sk = nk + (i << 3);
                const T* sv = nv + (i << 3);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    qk[j] = ElemTrait<fp8_e4m3>::cvt_byte(ElemTrait<T>::to_float(sk[j]) *
                                                          p.k_inv_scale);
                    qv[j] = ElemTrait<fp8_e4m3>::cvt_byte(ElemTrait<T>::to_float(sv[j]) *
                                                          p.v_inv_scale);
                }
                dk[i] = *reinterpret_cast<const uint2*>(qk);
                dv[i] = *reinterpret_cast<const uint2*>(qv);
            }
            return;
        }
    }

    for (int i = static_cast<int>(threadIdx.x); i < total; i += blockDim.x) {
        const int64_t src =
            static_cast<int64_t>(i / p.head_dim) * p.new_kv_h_stride + (i % p.head_dim);
        const int64_t dst = dst_base + i;
        if constexpr (Fp8) {
            static_cast<__nv_fp8_e4m3*>(const_cast<void*>(p.k_ptr))[dst] =
                __nv_fp8_e4m3(ElemTrait<T>::to_float(nk[src]) * p.k_inv_scale);
            static_cast<__nv_fp8_e4m3*>(const_cast<void*>(p.v_ptr))[dst] =
                __nv_fp8_e4m3(ElemTrait<T>::to_float(nv[src]) * p.v_inv_scale);
        } else {
            static_cast<T*>(const_cast<void*>(p.k_ptr))[dst] = nk[src];
            static_cast<T*>(const_cast<void*>(p.v_ptr))[dst] = nv[src];
        }
    }
}

template <typename T, bool Fp8> using CacheElem = std::conditional_t<Fp8, uint8_t, T>;

template <typename Traits, bool Fp8>
DEVICE_FORCEINLINE void copy_paged_vec(CacheElem<typename Traits::Elem, Fp8>* dK,
                                       CacheElem<typename Traits::Elem, Fp8>* dV,
                                       const AttentionParams& p,
                                       const PageCtx& ctx,
                                       int r,
                                       int d,
                                       int slot,
                                       bool valid) {
    using T = typename Traits::Elem;
    const int64_t gmem_off =
        static_cast<int64_t>(valid ? slot : 0) * ctx.pool_stride + ctx.head_off + d;
    if constexpr (Fp8) {
        const int foff = SharedFp8Layout<Traits::LD>::offset(r, d);
        astrai::cp_async<16>(dK + foff, static_cast<const __nv_fp8_e4m3*>(p.k_ptr) + gmem_off,
                             valid);
        astrai::cp_async<16>(dV + foff, static_cast<const __nv_fp8_e4m3*>(p.v_ptr) + gmem_off,
                             valid);
    } else {
        const int off = r * Traits::LD + Traits::SharedLayout::column(d, r);
        astrai::cp_async<16>(dK + off, static_cast<const T*>(p.k_ptr) + gmem_off, valid);
        astrai::cp_async<16>(dV + off, static_cast<const T*>(p.v_ptr) + gmem_off, valid);
    }
}

/* General paged KV tile loader for prefill and multi-query kernels (one page lookup per row). */
template <typename Traits, bool Fp8>
DEVICE_FORCEINLINE void load_paged_kv_tile(CacheElem<typename Traits::Elem, Fp8>* sK,
                                           CacheElem<typename Traits::Elem, Fp8>* sV,
                                           const AttentionParams& p,
                                           const PageCtx& ctx,
                                           int ti,
                                           int buf,
                                           int seq_len) {
    using Elem = CacheElem<typename Traits::Elem, Fp8>;
    constexpr int kVec = Fp8 ? kFp8Vec : Traits::VEC;
    constexpr int kRowThreads = Traits::HEAD_DIM / kVec;
    static_assert((Traits::BC * Traits::HEAD_DIM) % (32 * kVec) == 0,
                  "paged tile loader requires warp-uniform loop trips");
    static_assert(kRowThreads >= 1 && kRowThreads <= 32 && (kRowThreads & (kRowThreads - 1)) == 0,
                  "row threads must be a power of two <= 32");

    const int kv0 = ti * Traits::BC;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int leader = lane & ~(kRowThreads - 1);
    Elem* dK = sK + buf * Traits::BC * Traits::LD;
    Elem* dV = sV + buf * Traits::BC * Traits::LD;

#pragma unroll
    for (int i = static_cast<int>(threadIdx.x) * kVec; i < Traits::TOTAL;
         i += Traits::NUM_THREADS * kVec) {
        const int r = i / Traits::HEAD_DIM;
        const int d = i - r * Traits::HEAD_DIM;
        const int kc = kv0 + r;
        int slot = 0;
        if (lane == leader) slot = resolve_page_slot(p, ctx, kc, kc < seq_len);
        slot = __shfl_sync(0xffffffffu, slot, leader);
        copy_paged_vec<Traits, Fp8>(dK, dV, p, ctx, r, d, slot, slot >= 0);
    }
    astrai::cp_async_commit_group();
}

/* Branchless interior-tile fast path for 1-warp decode (all rows strictly in-cache & aligned). */
template <typename Traits, bool Fp8>
DEVICE_FORCEINLINE void load_paged_kv_cached(CacheElem<typename Traits::Elem, Fp8>* sK,
                                             CacheElem<typename Traits::Elem, Fp8>* sV,
                                             const AttentionParams& p,
                                             const PageCtx& ctx,
                                             int buf,
                                             int tokens) {
    using Elem = CacheElem<typename Traits::Elem, Fp8>;
    constexpr int kVec = Fp8 ? kFp8Vec : Traits::VEC;
    Elem* dK = sK + buf * Traits::BC * Traits::LD;
    Elem* dV = sV + buf * Traits::BC * Traits::LD;

#pragma unroll
    for (int i = static_cast<int>(threadIdx.x) * kVec; i < Traits::TOTAL;
         i += Traits::NUM_THREADS * kVec) {
        const int r = i / Traits::HEAD_DIM;
        const int d = i - r * Traits::HEAD_DIM;
        const int slot = __shfl_sync(0xffffffffu, tokens, r);
        copy_paged_vec<Traits, Fp8>(dK, dV, p, ctx, r, d, slot, true);
    }
    astrai::cp_async_commit_group();
}

/* Tail-tile 1-warp decode loader fusing single-token append (+ FP8 quantization) on seq_len - 1. */
template <typename Traits, bool Fp8>
DEVICE_FORCEINLINE void load_paged_kv_decode_tail(CacheElem<typename Traits::Elem, Fp8>* sK,
                                                  CacheElem<typename Traits::Elem, Fp8>* sV,
                                                  const AttentionParams& p,
                                                  const PageCtx& ctx,
                                                  int batch,
                                                  int kv_head,
                                                  int ti,
                                                  int buf,
                                                  int seq_len,
                                                  int tokens,
                                                  bool persist) {
    using T = typename Traits::Elem;
    using Elem = CacheElem<T, Fp8>;
    constexpr int kVec = Fp8 ? kFp8Vec : Traits::VEC;
    const int kv0 = ti * Traits::BC;
    const bool has_new = p.new_k_ptr != nullptr;
    Elem* dK = sK + buf * Traits::BC * Traits::LD;
    Elem* dV = sV + buf * Traits::BC * Traits::LD;

#pragma unroll
    for (int i = static_cast<int>(threadIdx.x) * kVec; i < Traits::TOTAL;
         i += Traits::NUM_THREADS * kVec) {
        const int r = i / Traits::HEAD_DIM;
        const int d = i - r * Traits::HEAD_DIM;
        const int kc = kv0 + r;
        const int slot = __shfl_sync(0xffffffffu, tokens, r);

        if (has_new && kc == seq_len - 1) {
            const int64_t src_off = static_cast<int64_t>(batch) * p.new_kv_token_stride +
                                    static_cast<int64_t>(kv_head) * p.new_kv_h_stride + d;
            const T* nk = static_cast<const T*>(p.new_k_ptr) + src_off;
            const T* nv = static_cast<const T*>(p.new_v_ptr) + src_off;
            if constexpr (Fp8) {
                const int foff = SharedFp8Layout<Traits::LD>::offset(r, d);
                alignas(16) uint8_t qk[kFp8Vec], qv[kFp8Vec];
#pragma unroll
                for (int j = 0; j < kFp8Vec; ++j) {
                    qk[j] = ElemTrait<fp8_e4m3>::cvt_byte(ElemTrait<T>::to_float(nk[j]) *
                                                          p.k_inv_scale);
                    qv[j] = ElemTrait<fp8_e4m3>::cvt_byte(ElemTrait<T>::to_float(nv[j]) *
                                                          p.v_inv_scale);
                }
                *reinterpret_cast<uint4*>(dK + foff) = *reinterpret_cast<const uint4*>(qk);
                *reinterpret_cast<uint4*>(dV + foff) = *reinterpret_cast<const uint4*>(qv);
                if (persist && slot >= 0) {
                    const int64_t dst_off =
                        static_cast<int64_t>(slot) * ctx.pool_stride + ctx.head_off + d;
                    *reinterpret_cast<uint4*>(
                        static_cast<__nv_fp8_e4m3*>(const_cast<void*>(p.k_ptr)) + dst_off) =
                        *reinterpret_cast<const uint4*>(qk);
                    *reinterpret_cast<uint4*>(
                        static_cast<__nv_fp8_e4m3*>(const_cast<void*>(p.v_ptr)) + dst_off) =
                        *reinterpret_cast<const uint4*>(qv);
                }
            } else {
                const int off = r * Traits::LD + Traits::SharedLayout::column(d, r);
                const bool aligned = ptr_aligned_16(nk) && ptr_aligned_16(nv);
                if (persist && slot >= 0) {
                    const int64_t dst_off =
                        static_cast<int64_t>(slot) * ctx.pool_stride + ctx.head_off + d;
                    T* dk = static_cast<T*>(const_cast<void*>(p.k_ptr)) + dst_off;
                    T* dv = static_cast<T*>(const_cast<void*>(p.v_ptr)) + dst_off;
                    if (aligned && ptr_aligned_16(dk) && ptr_aligned_16(dv)) {
                        *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(nk);
                        *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(nv);
                    } else {
#pragma unroll
                        for (int j = 0; j < Traits::VEC; ++j) {
                            dk[j] = nk[j];
                            dv[j] = nv[j];
                        }
                    }
                }
                if (aligned) {
                    astrai::cp_async<16>(dK + off, nk, true);
                    astrai::cp_async<16>(dV + off, nv, true);
                } else {
                    load_unaligned_pair<T, Traits::VEC>(dK + off, dV + off, nk, nv, true);
                }
            }
        } else {
            copy_paged_vec<Traits, Fp8>(dK, dV, p, ctx, r, d, slot, slot >= 0);
        }
    }
    astrai::cp_async_commit_group();
}

/* ---- 2. Split-KV partitioning, partial stores, and combine ---- */

struct SplitPlan {
    int blocks_per_split;
    int count;
    int block_n;

    template <int TileK> DEVICE_FORCEINLINE int tile_width() const {
        return blocks_per_split * (block_n / TileK);
    }
};

/* FA2 wave-efficiency partition depending solely on live request length (CUDA-graph invariant). */
DEVICE_FORCEINLINE SplitPlan compute_split_plan(const AttentionParams& p, int length) {
    const int bn = decode_block_n(p.head_dim, length);
    const int blocks = 1 + (length - 1) / bn;
    const int limit = min(p.num_splits, blocks);
    if (limit == 1) return {blocks, 1, bn};
    const int lane = static_cast<int>(threadIdx.x) & 31;
    constexpr int kGroups = MAX_SPLITS / 32;
    float efficiency[kGroups];
    float best = 0.0f;
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        const int n = 1 + lane + 32 * i;
        const bool eligible =
            n <= limit && (n == 1 || (blocks - 1) / n != (blocks - 1) / (n - 1));
        const float waves = n * p.waves_per_split;
        efficiency[i] = eligible ? waves / ceilf(waves) : 0.0f;
        best = fmaxf(best, efficiency[i]);
    }
#pragma unroll
    for (int step = 16; step > 0; step >>= 1)
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, step));
    int selected = MAX_SPLITS;
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        const unsigned good = __ballot_sync(0xffffffffu, efficiency[i] >= 0.85f * best);
        if (good) {
            selected = 32 * i + __ffs(good);
            break;
        }
    }
    const int width = 1 + (blocks - 1) / selected;
    return {width, 1 + (blocks - 1) / width, bn};
}

inline void configure_kv_splits(AttentionParams& p, int work_per_request, int ctas_per_sm = 2) {
    const int sms = astrai::device_facts().sms;
    p.waves_per_split = static_cast<float>(work_per_request) / (ctas_per_sm * sms);
    const int min_bn = decode_min_block_n(p.head_dim);
    p.num_splits = p.waves_per_split >= 0.8f || p.kv_len == 0
                       ? 1
                       : std::min(MAX_SPLITS, 1 + (p.kv_len - 1) / min_bn);
}

template <typename Traits, bool MultiQ>
DEVICE_FORCEINLINE void store_split_rows(const AttentionParams& p,
                                         int batch,
                                         const int (&heads)[2],
                                         const int (&tokens)[2],
                                         const bool (&valid)[2],
                                         const AttentionAccumulator<Traits>& accum,
                                         int lane) {
    const int column = Traits::FragmentLayout::column(lane);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!valid[r]) continue;
        const size_t token = MultiQ ? static_cast<size_t>(batch) * p.q_len + tokens[r]
                                    : static_cast<size_t>(batch);
        const size_t slot = (token * p.q_head + heads[r]) * p.split_stride + blockIdx.y;
        float* output = p.o_part + slot * Traits::HEAD_DIM;
#pragma unroll
        for (int i = 0; i < Traits::DN8; ++i) {
            *reinterpret_cast<float2*>(output + i * 8 + column) =
                make_float2(accum.output[i][2 * r], accum.output[i][2 * r + 1]);
        }
        if (column == 0) {
            p.ml_part[slot * 2] = accum.rows[r].m;
            p.ml_part[slot * 2 + 1] = accum.rows[r].l;
        }
    }
}

template <typename Traits, bool Vectorized, bool MultiQ>
DEVICE_FORCEINLINE void store_decode_or_split(const AttentionParams& p,
                                              int batch,
                                              const int (&heads)[2],
                                              const int (&tokens)[2],
                                              const int (&offsets)[2],
                                              const bool (&valid)[2],
                                              const AttentionAccumulator<Traits>& accum,
                                              int lane) {
    if (!p.o_part) {
        store_output_rows<Traits, Vectorized>(p.o_ptr, offsets, valid, accum, p.v_scale, lane);
        return;
    }
    store_split_rows<Traits, MultiQ>(p, batch, heads, tokens, valid, accum, lane);
}

/* Zero-SMEM, zero-barrier D-thread split combine (bitwise CUDA-graph invariant). */
template <typename T, int HeadDim, bool FixedSplits = false, bool MultiQ = false>
__global__ void split_kv_combine_kernel(const AttentionParams p) {
    const int bh = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const int token = bh / p.q_head;
    const int batch = MultiQ ? (token / p.q_len) : token;
    const int q_head = bh - token * p.q_head;

    const int out_offset = token * p.q_l_stride + q_head * p.q_h_stride;
    const size_t split_base = static_cast<size_t>(bh) * p.split_stride;
    const float* mlp = p.ml_part + split_base * 2;
    const float* op = p.o_part + split_base * HeadDim;
    const float scale_log2 = p.scale * LOG2E;
    const int length = paged_kv_len(p, batch);

    if constexpr (FixedSplits) {
        const int splits = length > 0 ? (length - 1) / p.kv_split_size + 1 : 0;
        SoftmaxState total;
        float acc = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const SoftmaxState part{mlp[2 * s], mlp[2 * s + 1]};
            if (part.l == 0.0f) continue;
            float alpha, beta;
            merge_softmax(total, part, alpha, beta, scale_log2);
            acc = merge_output(acc, op[static_cast<size_t>(s) * HeadDim + d], alpha, beta);
        }
        const float inv = total.l > 1e-20f ? p.v_scale / total.l : 0.0f;
        static_cast<T*>(p.o_ptr)[out_offset + d] = ElemTrait<T>::from_float(acc * inv);
        return;
    }

    const int active_splits = compute_split_plan(p, length).count;
    if (active_splits == 1) {
        const float inv = mlp[1] > 1e-20f ? p.v_scale / mlp[1] : 0.0f;
        static_cast<T*>(p.o_ptr)[out_offset + d] = ElemTrait<T>::from_float(op[d] * inv);
        return;
    }
    if (active_splits == 2) {
        SoftmaxState st;
        float acc = 0.0f;
        for (int s = 0; s < 2; ++s) {
            const float mi = mlp[s * 2];
            if (mi <= -FLT_MAX) continue;
            const float li = mlp[s * 2 + 1];
            float corr, e;
            softmax_step(st, mi, li, corr, e, scale_log2);
            acc = fmaf(acc, corr, op[static_cast<size_t>(s) * HeadDim + d] * e);
        }
        const float inv = st.l > 1e-20f ? p.v_scale / st.l : 0.0f;
        static_cast<T*>(p.o_ptr)[out_offset + d] = ElemTrait<T>::from_float(acc * inv);
        return;
    }

    constexpr int kGroups = MAX_SPLITS / 32;
    float weights[kGroups];
    float max_m, sum_l;
    warp_split_weights<kGroups>(mlp, active_splits, scale_log2, d & 31, weights, max_m, sum_l);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        const int s_end = min(active_splits, 32 * (i + 1));
        for (int s = 32 * i; s < s_end; ++s) {
            const float w = __shfl_sync(0xffffffffu, weights[i], s & 31);
            acc = fmaf(op[static_cast<size_t>(s) * HeadDim + d], w, acc);
        }
    }
    const float inv_sum = sum_l > 1e-20f ? p.v_scale / sum_l : 0.0f;
    static_cast<T*>(p.o_ptr)[out_offset + d] = ElemTrait<T>::from_float(acc * inv_sum);
}

/* ---- 3. 1-warp single-token paged decode kernel (s_q == 1) ---- */

template <typename T, int HeadDim, bool Fp8, bool HasMask, bool FixedSplits>
__global__ void paged_decode_kernel(const AttentionParams p) {
    constexpr int kBC = (HeadDim == 32 && !FixedSplits) ? 32 : 16;
    constexpr int kStages = 2;
    using Traits = KernelTraits<HeadDim, kBC, 1, kStages, T>;
    using Mma = AttentionMma<Traits>;
    using Layout = typename Traits::FragmentLayout;

    const int lane = static_cast<int>(threadIdx.x);
    const bool flat_z = static_cast<int64_t>(p.batch) * p.kv_head <= 65535;
    const int pass = flat_z ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) / p.kv_head);
    const int kv_head = flat_z ? (static_cast<int>(blockIdx.z) % p.kv_head)
                               : (static_cast<int>(blockIdx.x) % p.kv_head);
    const int batch = flat_z ? (static_cast<int>(blockIdx.z) / p.kv_head)
                             : static_cast<int>(blockIdx.z);
    const int split = static_cast<int>(blockIdx.y);

    constexpr int kMaxG = Traits::BR;
    const int g_total = p.q_head / p.kv_head;
    const int g_begin = pass * kMaxG;
    const int g_count = min(kMaxG, g_total - g_begin);
    const int q_head0 = kv_head * g_total + g_begin;

    const int seq_len = paged_kv_len(p, batch);
    const int tiles_total = (seq_len + kBC - 1) / kBC;
    int chunk;
    if constexpr (FixedSplits) {
        chunk = p.kv_split_size / kBC;
    } else {
        const auto part = compute_split_plan(p, seq_len);
        if (split >= part.count) return;
        chunk = part.template tile_width<kBC>();
    }
    const int first = split * chunk;
    if (first >= tiles_total) return;
    const int ntiles = min(chunk, tiles_total - first);

    const PageCtx ctx = make_page_ctx<HeadDim>(p, batch, kv_head);
    const float scale_log2 = p.scale * LOG2E;
    const int row_count = g_count <= Layout::kRowGroup ? 1 : 2;

    int q_head[2], q_tok[2], q_off[2];
    bool q_valid[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local_head = Layout::row(lane, r);
        q_head[r] = q_head0 + local_head;
        q_tok[r] = 0;
        q_valid[r] = local_head < g_count;
        q_off[r] = q_valid[r] ? (batch * p.q_l_stride + q_head[r] * p.q_h_stride) : 0;
    }

    typename Traits::QueryFragment query;
    Mma::load_query(p.q_ptr, q_off, q_valid, lane, query);
    const RowMask<Layout, HasMask> mask{p, batch, q_head, q_tok, q_valid,
                                        VisibleKeys<false>{seq_len, 1}, lane};

    using SmemElem = CacheElem<T, Fp8>;
    __shared__ alignas(16) SmemElem sK[kStages * kBC * HeadDim];
    __shared__ alignas(16) SmemElem sV[kStages * kBC * HeadDim];

    auto prefetch_tokens = [&](int ti) {
        const int kc = ti * kBC + lane;
        return resolve_page_slot(p, ctx, kc, lane < kBC && kc < seq_len);
    };

    auto load_tile = [&](int ti, int buf, int tokens) {
        if (ti + 1 < tiles_total) {
            load_paged_kv_cached<Traits, Fp8>(sK, sV, p, ctx, buf, tokens);
        } else {
            load_paged_kv_decode_tail<Traits, Fp8>(sK, sV, p, ctx, batch, kv_head, ti, buf,
                                                   seq_len, tokens, pass == 0);
        }
    };

    constexpr auto kReduction = FixedSplits ? SumReduction::PerTile : SumReduction::Deferred;
    AttentionAccumulator<Traits> accum;

    auto process_tile = [&](int it, int buf) {
        const SmemElem* bK = sK + buf * kBC * HeadDim;
        const SmemElem* bV = sV + buf * kBC * HeadDim;
        const int kv0 = (first + it) * kBC;
        typename Traits::ScoreFragment scores;
        if constexpr (Fp8)
            Mma::scores_fp8(query, bK, lane, scores);
        else
            Mma::scores(query, bK, lane, scores);
        if (HasMask || seq_len - kv0 < kBC) mask.apply(scores, kv0);
        accum.template update_softmax<kReduction>(scores, scale_log2, row_count);
        if constexpr (Fp8)
            Mma::values_fp8(scores, bV, lane, accum.output);
        else
            Mma::values(scores, bV, lane, accum.output);
    };

    if (ntiles >= kStages) {
#pragma unroll
        for (int i = 0; i < kStages; ++i)
            load_tile(first + i, i, prefetch_tokens(first + i));

        for (int it = 0; it < ntiles; ++it) {
            const int next = it + kStages;
            const int tokens = next < ntiles ? prefetch_tokens(first + next) : -1;
            if (it + 1 == ntiles)
                astrai::cp_async_wait_group<0>();
            else
                astrai::cp_async_wait_group<kStages - 1>();
            __syncwarp();
            process_tile(it, it & (kStages - 1));
            __syncwarp();
            if (next < ntiles) load_tile(first + next, next & (kStages - 1), tokens);
        }
    } else {
        for (int i = 0; i < ntiles; ++i)
            load_tile(first + i, i, prefetch_tokens(first + i));
        astrai::cp_async_wait_all();
        __syncwarp();
        for (int it = 0; it < ntiles; ++it)
            process_tile(it, it);
    }

    if constexpr (!FixedSplits) accum.finish_sum();
    store_decode_or_split<Traits, false, false>(p, batch, q_head, q_tok, q_off, q_valid, accum,
                                                lane);
}

/* 2-warp Split-D paged decode for D=256 BF16/FP16 (zero spills, 34 KB SMEM, bitwise invariant). */
template <typename T, bool HasMask, bool FixedSplits>
__global__ void paged_decode_d256_splitd_kernel(const AttentionParams p) {
    constexpr int kHeadDim = 256;
    constexpr int kHalfD = 128;
    constexpr int kBC = 16;
    constexpr int kStages = 2;
    using FullTraits = KernelTraits<kHeadDim, kBC, 2, kStages, T>;
    using HalfTraits = KernelTraits<kHalfD, kBC, 1, kStages, T>;
    using HalfMma = AttentionMma<HalfTraits>;
    using Atom = typename HalfTraits::Atom;
    using Layout = typename HalfTraits::FragmentLayout;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d_off = warp * kHalfD;

    const bool flat_z = static_cast<int64_t>(p.batch) * p.kv_head <= 65535;
    const int pass = flat_z ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) / p.kv_head);
    const int kv_head = flat_z ? (static_cast<int>(blockIdx.z) % p.kv_head)
                               : (static_cast<int>(blockIdx.x) % p.kv_head);
    const int batch = flat_z ? (static_cast<int>(blockIdx.z) / p.kv_head)
                             : static_cast<int>(blockIdx.z);
    const int split = static_cast<int>(blockIdx.y);

    constexpr int kMaxG = HalfTraits::BR;
    const int g_total = p.q_head / p.kv_head;
    const int g_begin = pass * kMaxG;
    const int g_count = min(kMaxG, g_total - g_begin);
    const int q_head0 = kv_head * g_total + g_begin;

    const int seq_len = paged_kv_len(p, batch);
    const int tiles_total = (seq_len + kBC - 1) / kBC;
    int chunk;
    if constexpr (FixedSplits) {
        chunk = p.kv_split_size / kBC;
    } else {
        const auto part = compute_split_plan(p, seq_len);
        if (split >= part.count) return;
        chunk = part.template tile_width<kBC>();
    }
    const int first = split * chunk;
    if (first >= tiles_total) return;
    const int ntiles = min(chunk, tiles_total - first);

    const PageCtx ctx = make_page_ctx<kHeadDim>(p, batch, kv_head);
    const float scale_log2 = p.scale * LOG2E;
    const int row_count = g_count <= Layout::kRowGroup ? 1 : 2;

    int q_head[2], q_tok[2], q_off[2];
    bool q_valid[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local_head = Layout::row(lane, r);
        q_head[r] = q_head0 + local_head;
        q_tok[r] = 0;
        q_valid[r] = local_head < g_count;
        q_off[r] = q_valid[r] ? (batch * p.q_l_stride + q_head[r] * p.q_h_stride + d_off) : 0;
    }

    typename HalfTraits::QueryFragment query;
    HalfMma::load_query(p.q_ptr, q_off, q_valid, lane, query);
    const RowMask<Layout, HasMask> mask{p, batch, q_head, q_tok, q_valid,
                                        VisibleKeys<false>{seq_len, 1}, lane};

    __shared__ alignas(16) T sK[kStages * kBC * kHeadDim];
    __shared__ alignas(16) T sV[kStages * kBC * kHeadDim];
    __shared__ alignas(16) float sS[2][HalfTraits::NC8][32][4];

    auto prefetch_tokens = [&](int ti) {
        const int kc = ti * kBC + lane;
        return resolve_page_slot(p, ctx, kc, lane < kBC && kc < seq_len);
    };

    auto load_tile = [&](int ti, int buf, int tokens) {
        if (ti + 1 < tiles_total) {
            load_paged_kv_cached<FullTraits, false>(sK, sV, p, ctx, buf, tokens);
        } else {
            load_paged_kv_decode_tail<FullTraits, false>(sK, sV, p, ctx, batch, kv_head, ti, buf,
                                                         seq_len, tokens, pass == 0);
        }
    };

    constexpr auto kReduction = FixedSplits ? SumReduction::PerTile : SumReduction::Deferred;
    AttentionAccumulator<HalfTraits> accum;

    auto process_tile = [&](int it, int buf) {
        const T* bK = sK + buf * kBC * kHeadDim + d_off;
        const T* bV = sV + buf * kBC * kHeadDim + d_off;
        const int kv0 = (first + it) * kBC;

        typename HalfTraits::ScoreFragment partial;
#pragma unroll
        for (int n = 0; n < HalfTraits::NC8; n += 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                partial[n][i] = partial[n + 1][i] = 0.0f;
            const int row = n * Atom::Shape::kN + (lane & 7) + (lane >> 4) * Atom::Shape::kN;
#pragma unroll
            for (int k = 0; k < HalfTraits::KD; ++k) {
                unsigned b[4];
                HalfMma::template load_b_pair<false, kHeadDim, SharedTileLayout<kHeadDim>>(
                    b, bK, row, k * Atom::Shape::kK + (lane & 8));
                Atom::fma(partial[n], query[k], b, partial[n]);
                Atom::fma(partial[n + 1], query[k], b + 2, partial[n + 1]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sS[warp][n][lane][i] = partial[n][i];
                sS[warp][n + 1][lane][i] = partial[n + 1][i];
            }
        }
        __syncthreads();

        // Float32 addition is strictly commutative, so both warps obtain bitwise-identical scores.
        typename HalfTraits::ScoreFragment scores;
#pragma unroll
        for (int n = 0; n < HalfTraits::NC8; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                scores[n][i] = sS[0][n][lane][i] + sS[1][n][lane][i];
        }
        if (HasMask || seq_len - kv0 < kBC) mask.apply(scores, kv0);
        accum.template update_softmax<kReduction>(scores, scale_log2, row_count);

#pragma unroll
        for (int kt2 = 0; kt2 < HalfTraits::KT2; ++kt2) {
            unsigned Pa[Atom::kARegs];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const auto& w = scores[2 * kt2 + n];
                Pa[2 * n] = ElemTrait<T>::pack2(w[0], w[1]);
                Pa[2 * n + 1] = ElemTrait<T>::pack2(w[2], w[3]);
            }
            const int row = kt2 * Atom::Shape::kK + (lane & 15);
#pragma unroll
            for (int n = 0; n < HalfTraits::DN8; n += 2) {
                unsigned b[4];
                const int col = (n + (lane >> 4)) * Atom::Shape::kN;
                HalfMma::template load_b_pair<true, kHeadDim, SharedTileLayout<kHeadDim>>(
                    b, bV, row, col);
                Atom::fma(accum.output[n], Pa, b, accum.output[n]);
                Atom::fma(accum.output[n + 1], Pa, b + 2, accum.output[n + 1]);
            }
        }
    };

    if (ntiles >= kStages) {
#pragma unroll
        for (int i = 0; i < kStages; ++i)
            load_tile(first + i, i, prefetch_tokens(first + i));

        for (int it = 0; it < ntiles; ++it) {
            const int next = it + kStages;
            const int tokens = next < ntiles ? prefetch_tokens(first + next) : -1;
            if (it + 1 == ntiles)
                astrai::cp_async_wait_group<0>();
            else
                astrai::cp_async_wait_group<kStages - 1>();
            __syncthreads();
            process_tile(it, it & (kStages - 1));
            __syncthreads();
            if (next < ntiles) load_tile(first + next, next & (kStages - 1), tokens);
        }
    } else {
        for (int i = 0; i < ntiles; ++i)
            load_tile(first + i, i, prefetch_tokens(first + i));
        astrai::cp_async_wait_all();
        __syncthreads();
        for (int it = 0; it < ntiles; ++it) {
            process_tile(it, it);
            if (it + 1 < ntiles) __syncthreads();
        }
    }

    if constexpr (!FixedSplits) accum.finish_sum();
    if (!p.o_part) {
        store_output_rows<HalfTraits, false>(p.o_ptr, q_off, q_valid, accum, p.v_scale, lane);
    } else {
        const int column = Layout::column(lane);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (!q_valid[r]) continue;
            const size_t slot =
                (static_cast<size_t>(batch) * p.q_head + q_head[r]) * p.split_stride + blockIdx.y;
            float* output = p.o_part + slot * kHeadDim + d_off;
#pragma unroll
            for (int i = 0; i < HalfTraits::DN8; ++i) {
                *reinterpret_cast<float2*>(output + i * 8 + column) =
                    make_float2(accum.output[i][2 * r], accum.output[i][2 * r + 1]);
            }
            if (warp == 0 && column == 0) {
                p.ml_part[slot * 2] = accum.rows[r].m;
                p.ml_part[slot * 2 + 1] = accum.rows[r].l;
            }
        }
    }
}

/* 1-warp sQ paged decode for D=256 FP8 (zero spills, 24 KB SMEM -> 4 CTAs/SM). */
template <typename T, bool HasMask, bool FixedSplits>
__global__ void paged_decode_d256_fp8_sq_kernel(const AttentionParams p) {
    constexpr int kHeadDim = 256;
    constexpr int kBC = 16;
    constexpr int kStages = 2;
    using Traits = KernelTraits<kHeadDim, kBC, 1, kStages, T>;
    using Mma = AttentionMma<Traits>;
    using Layout = typename Traits::FragmentLayout;

    const int lane = static_cast<int>(threadIdx.x);
    const bool flat_z = static_cast<int64_t>(p.batch) * p.kv_head <= 65535;
    const int pass = flat_z ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) / p.kv_head);
    const int kv_head = flat_z ? (static_cast<int>(blockIdx.z) % p.kv_head)
                               : (static_cast<int>(blockIdx.x) % p.kv_head);
    const int batch = flat_z ? (static_cast<int>(blockIdx.z) / p.kv_head)
                             : static_cast<int>(blockIdx.z);
    const int split = static_cast<int>(blockIdx.y);

    constexpr int kMaxG = Traits::BR;
    const int g_total = p.q_head / p.kv_head;
    const int g_begin = pass * kMaxG;
    const int g_count = min(kMaxG, g_total - g_begin);
    const int q_head0 = kv_head * g_total + g_begin;

    const int seq_len = paged_kv_len(p, batch);
    const int tiles_total = (seq_len + kBC - 1) / kBC;
    int chunk;
    if constexpr (FixedSplits) {
        chunk = p.kv_split_size / kBC;
    } else {
        const auto part = compute_split_plan(p, seq_len);
        if (split >= part.count) return;
        chunk = part.template tile_width<kBC>();
    }
    const int first = split * chunk;
    if (first >= tiles_total) return;
    const int ntiles = min(chunk, tiles_total - first);

    const PageCtx ctx = make_page_ctx<kHeadDim>(p, batch, kv_head);
    const float scale_log2 = p.scale * LOG2E;
    const int row_count = g_count <= Layout::kRowGroup ? 1 : 2;

    int q_head[2], q_tok[2], q_off[2];
    bool q_valid[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local_head = Layout::row(lane, r);
        q_head[r] = q_head0 + local_head;
        q_tok[r] = 0;
        q_valid[r] = local_head < g_count;
        q_off[r] = q_valid[r] ? (batch * p.q_l_stride + q_head[r] * p.q_h_stride) : 0;
    }

    __shared__ alignas(16) T sQ[kMaxG * kHeadDim];
    __shared__ alignas(16) uint8_t sK[kStages * kBC * kHeadDim];
    __shared__ alignas(16) uint8_t sV[kStages * kBC * kHeadDim];

    const T* q_base = static_cast<const T*>(p.q_ptr) + static_cast<int64_t>(batch) * p.q_l_stride;
    const bool q_aligned = ptr_aligned_16(q_base) && ((p.q_h_stride & 7) == 0);
    if (q_aligned) {
#pragma unroll
        for (int i = lane * Traits::VEC; i < kMaxG * kHeadDim; i += 32 * Traits::VEC) {
            const int r = i / kHeadDim;
            const int d = i - r * kHeadDim;
            const bool valid = r < g_count;
            const T* src =
                q_base + (valid ? static_cast<int64_t>(q_head0 + r) * p.q_h_stride : 0) + d;
            const int off = r * kHeadDim + SharedTileLayout<kHeadDim>::column(d, r);
            astrai::cp_async<16>(sQ + off, src, valid);
        }
        astrai::cp_async_commit_group();
    } else {
        const T zero_t = ElemTrait<T>::from_float(0.0f);
        for (int i = lane * Traits::VEC; i < kMaxG * kHeadDim; i += 32 * Traits::VEC) {
            const int r = i / kHeadDim;
            const int d = i - r * kHeadDim;
            const bool valid = r < g_count;
            const T* src =
                q_base + (valid ? static_cast<int64_t>(q_head0 + r) * p.q_h_stride : 0) + d;
            const int off = r * kHeadDim + SharedTileLayout<kHeadDim>::column(d, r);
#pragma unroll
            for (int j = 0; j < Traits::VEC; ++j) sQ[off + j] = valid ? src[j] : zero_t;
        }
    }

    const RowMask<Layout, HasMask> mask{p, batch, q_head, q_tok, q_valid,
                                        VisibleKeys<false>{seq_len, 1}, lane};

    auto prefetch_tokens = [&](int ti) {
        const int kc = ti * kBC + lane;
        return resolve_page_slot(p, ctx, kc, lane < kBC && kc < seq_len);
    };

    auto load_tile = [&](int ti, int buf, int tokens) {
        if (ti + 1 < tiles_total) {
            load_paged_kv_cached<Traits, true>(sK, sV, p, ctx, buf, tokens);
        } else {
            load_paged_kv_decode_tail<Traits, true>(sK, sV, p, ctx, batch, kv_head, ti, buf,
                                                    seq_len, tokens, pass == 0);
        }
    };

    constexpr auto kReduction = FixedSplits ? SumReduction::PerTile : SumReduction::Deferred;
    AttentionAccumulator<Traits> accum;

    auto process_tile = [&](int it, int buf) {
        const uint8_t* bK = sK + buf * kBC * kHeadDim;
        const uint8_t* bV = sV + buf * kBC * kHeadDim;
        const int kv0 = (first + it) * kBC;
        typename Traits::ScoreFragment scores;
        Mma::scores_fp8_from_smem(sQ, bK, lane, scores);
        if (HasMask || seq_len - kv0 < kBC) mask.apply(scores, kv0);
        accum.template update_softmax<kReduction>(scores, scale_log2, row_count);
        Mma::values_fp8(scores, bV, lane, accum.output);
    };

    if (ntiles >= kStages) {
#pragma unroll
        for (int i = 0; i < kStages; ++i)
            load_tile(first + i, i, prefetch_tokens(first + i));

        for (int it = 0; it < ntiles; ++it) {
            const int next = it + kStages;
            const int tokens = next < ntiles ? prefetch_tokens(first + next) : -1;
            if (it + 1 == ntiles)
                astrai::cp_async_wait_group<0>();
            else
                astrai::cp_async_wait_group<kStages - 1>();
            __syncwarp();
            process_tile(it, it & (kStages - 1));
            __syncwarp();
            if (next < ntiles) load_tile(first + next, next & (kStages - 1), tokens);
        }
    } else {
        for (int i = 0; i < ntiles; ++i)
            load_tile(first + i, i, prefetch_tokens(first + i));
        astrai::cp_async_wait_all();
        __syncwarp();
        for (int it = 0; it < ntiles; ++it)
            process_tile(it, it);
    }

    if constexpr (!FixedSplits) accum.finish_sum();
    store_decode_or_split<Traits, false, false>(p, batch, q_head, q_tok, q_off, q_valid, accum,
                                                lane);
}

/* ---- 4. Paged prefill & multi-query Split-KV kernel (s_q > 1 / varlen) ---- */

template <typename T,
          int HeadDim,
          int BC,
          int Warps,
          bool VarlenQ,
          bool Fp8,
          bool IsCausal,
          bool HasMask,
          bool FixedSplits,
          bool SplitKV>
__global__ void paged_prefill_kernel(const AttentionParams p) {
    constexpr int kStages = 2;
    constexpr int kBM = Warps * 16;
    using Traits = KernelTraits<HeadDim, BC, Warps, kStages, T>;
    using Mma = AttentionMma<Traits>;
    using Layout = typename Traits::FragmentLayout;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = p.q_head / p.kv_head;
    const float scale_log2 = p.scale * LOG2E;

    int batch, kv_head, packed0;
    if constexpr (SplitKV) {
        const bool flat_z = static_cast<int64_t>(p.batch) * p.kv_head <= 65535;
        kv_head = flat_z ? (static_cast<int>(blockIdx.z) % p.kv_head)
                         : (static_cast<int>(blockIdx.x) % p.kv_head);
        batch = flat_z ? (static_cast<int>(blockIdx.z) / p.kv_head)
                       : static_cast<int>(blockIdx.z);
        const int q_tile = flat_z ? static_cast<int>(blockIdx.x)
                                  : (static_cast<int>(blockIdx.x) / p.kv_head);
        const int q_dim = flat_z ? static_cast<int>(gridDim.x)
                                 : (static_cast<int>(gridDim.x) / p.kv_head);
        const int q_block = IsCausal ? (q_dim - 1 - q_tile) : q_tile;
        packed0 = q_block * kBM;
    } else {
        const int q_blocks = VarlenQ
                                 ? (static_cast<int>(static_cast<int64_t>(p.q_len) * group / kBM) +
                                    p.batch)
                                 : ((p.q_len * group + kBM - 1) / kBM);
        const bool wave_y = IsCausal && q_blocks <= 65535;
        int grid_batch, q_block;
        if (wave_y) {
            const int bk = static_cast<int>(blockIdx.x);
            grid_batch = bk / p.kv_head;
            kv_head = bk - grid_batch * p.kv_head;
            q_block = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
        } else {
            grid_batch = static_cast<int>(blockIdx.z);
            kv_head = static_cast<int>(blockIdx.y);
            const int raw_q = static_cast<int>(blockIdx.x);
            q_block = IsCausal ? (static_cast<int>(gridDim.x) - 1 - raw_q) : raw_q;
        }
        if constexpr (VarlenQ) {
            batch = segment_for_tile(p.cu_seqlens_q, p.batch, group, kBM, q_block);
            const int first_tile =
                static_cast<int>(static_cast<int64_t>(p.cu_seqlens_q[batch]) * group / kBM) + batch;
            packed0 = (q_block - first_tile) * kBM;
        } else {
            batch = grid_batch;
            packed0 = q_block * kBM;
        }
    }

    const int q_start = VarlenQ ? p.cu_seqlens_q[batch] : 0;
    const int q_len = VarlenQ ? (p.cu_seqlens_q[batch + 1] - q_start) : p.q_len;
    if (packed0 >= group * q_len) return;

    const int seq_len = paged_kv_len(p, batch);
    int split_first = 0, split_width = 0;
    if constexpr (SplitKV) {
        const auto part = compute_split_plan(p, seq_len);
        if (static_cast<int>(blockIdx.y) >= part.count) return;
        split_width = part.template tile_width<BC>();
        split_first = static_cast<int>(blockIdx.y) * split_width;
    }

    const int warp_begin = packed0 + warp * Traits::BR;
    int q_head[2], q_tok[2], q_off[2];
    bool q_valid[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int packed = warp_begin + Layout::row(lane, r);
        const int token = packed / group;
        const int head = kv_head * group + (packed - token * group);
        q_tok[r] = token;
        q_head[r] = head;
        q_valid[r] = token < q_len;
        if constexpr (VarlenQ) {
            q_off[r] = q_valid[r] ? ((q_start + token) * p.q_l_stride + head * p.q_h_stride) : 0;
        } else {
            q_off[r] = q_valid[r]
                           ? (batch * p.q_b_stride + head * p.q_h_stride + token * p.q_l_stride)
                           : 0;
        }
    }

    typename Traits::QueryFragment query;
    Mma::load_query(p.q_ptr, q_off, q_valid, lane, query);

    const VisibleKeys<IsCausal> keys{seq_len, q_len};
    const RowMask<Layout, HasMask> mask{p, batch, q_head, q_tok, q_valid, keys, lane};
    const int full_tiles = keys.count(packed0 / group) / BC;
    const int warp_end = keys.count((warp_begin + Traits::BR - 1) / group);
    const int block_end = keys.count((packed0 + kBM - 1) / group);
    const int tiles = (block_end + BC - 1) / BC;
    const PageCtx ctx = make_page_ctx<HeadDim>(p, batch, kv_head);

    using SmemElem = CacheElem<T, Fp8>;
    __shared__ alignas(16) SmemElem sK[kStages * BC * HeadDim];
    __shared__ alignas(16) SmemElem sV[kStages * BC * HeadDim];
    constexpr auto kReduction = FixedSplits ? SumReduction::PerTile : SumReduction::Deferred;

    auto run_tiles = [&](int begin, int end, AttentionAccumulator<Traits>& acc) {
        if (begin >= end) return;
        load_paged_kv_tile<Traits, Fp8>(sK, sV, p, ctx, begin, begin & 1, seq_len);
        for (int ti = begin; ti < end; ++ti) {
            const int buf = ti & 1;
            astrai::cp_async_wait_group<0>();
            __syncthreads();
            if (ti + 1 < end)
                load_paged_kv_tile<Traits, Fp8>(sK, sV, p, ctx, ti + 1, (ti + 1) & 1, seq_len);

            const int kv0 = ti * BC;
            if (!IsCausal || kv0 < warp_end) {
                const SmemElem* bK = sK + buf * BC * HeadDim;
                const SmemElem* bV = sV + buf * BC * HeadDim;
                typename Traits::ScoreFragment scores;
                if constexpr (Fp8)
                    Mma::scores_fp8(query, bK, lane, scores);
                else
                    Mma::scores(query, bK, lane, scores);
                if (HasMask || ti >= full_tiles) mask.apply(scores, kv0);
                acc.template update_softmax<kReduction>(scores, scale_log2);
                if constexpr (Fp8)
                    Mma::values_fp8(scores, bV, lane, acc.output);
                else
                    Mma::values(scores, bV, lane, acc.output);
            }
        }
    };

    AttentionAccumulator<Traits> accum;
    if constexpr (FixedSplits) {
        const int split_tiles = p.kv_split_size / BC;
        if (tiles > split_tiles) {
            for (int begin = 0; begin < tiles; begin += split_tiles) {
                if (begin) __syncthreads();
                AttentionAccumulator<Traits> partial;
                run_tiles(begin, min(begin + split_tiles, tiles), partial);
                accum.merge(partial, scale_log2);
            }
        } else {
            run_tiles(0, tiles, accum);
        }
    } else if constexpr (SplitKV) {
        run_tiles(split_first, split_first + min(split_width, max(0, tiles - split_first)), accum);
        accum.finish_sum();
    } else {
        run_tiles(0, tiles, accum);
        accum.finish_sum();
    }

    if constexpr (SplitKV) {
        store_decode_or_split<Traits, true, true>(p, batch, q_head, q_tok, q_off, q_valid, accum,
                                                  lane);
    } else {
        store_output_rows<Traits, true>(p.o_ptr, q_off, q_valid, accum, p.v_scale, lane);
    }
}

/* ---- 5. Flat host launchers ---- */

inline void
launch_append_kv(AttentionParams& p, DType dtype, bool fp8_cache, cudaStream_t stream) {
    const dim3 append_grid(p.q_len, p.cu_seqlens_q ? 1 : p.batch);
    ASTRAI_BOOL_SWITCH(fp8_cache, Fp8, {
        if (dtype == DType::kBFloat16)
            append_kv_kernel<bf16, Fp8><<<append_grid, kAppendThreads, 0, stream>>>(p);
        else
            append_kv_kernel<fp16, Fp8><<<append_grid, kAppendThreads, 0, stream>>>(p);
    });
    ASTRAI_LAUNCH_CHECK();
}

template <int HeadDim, typename T, bool Fp8, typename Allocate>
inline void launch_paged_decode(AttentionParams& p, cudaStream_t stream, Allocate& allocate) {
    ASTRAI_BOOL_SWITCH(p.mask != nullptr, HasMask, {
        ASTRAI_BOOL_SWITCH(p.kv_split_size != 0, FixedSplits, {
            const int passes = (p.q_head / p.kv_head + 15) / 16;
            const int blocks = p.kv_head * passes;
            if constexpr (FixedSplits) {
                p.num_splits = p.kv_len > 0 ? (p.kv_len - 1) / p.kv_split_size + 1 : 1;
            } else {
                constexpr int kDecodeCtasPerSm = (HeadDim == 256 && !Fp8) ? 2 : 4;
                configure_kv_splits(p, blocks, kDecodeCtasPerSm);
            }
            const bool direct = p.num_splits == 1;
            allocate(direct);
            if (direct) p.o_part = nullptr;
            const bool flat_z = static_cast<int64_t>(p.batch) * p.kv_head <= 65535;
            const dim3 grid(flat_z ? blocks / p.kv_head : blocks, p.num_splits,
                            flat_z ? p.batch * p.kv_head : p.batch);
            if constexpr (HeadDim == 256 && !Fp8) {
                paged_decode_d256_splitd_kernel<T, HasMask, FixedSplits>
                    <<<grid, 64, 0, stream>>>(p);
            } else if constexpr (HeadDim == 256 && Fp8) {
                paged_decode_d256_fp8_sq_kernel<T, HasMask, FixedSplits>
                    <<<grid, 32, 0, stream>>>(p);
            } else {
                paged_decode_kernel<T, HeadDim, Fp8, HasMask, FixedSplits>
                    <<<grid, 32, 0, stream>>>(p);
            }
            ASTRAI_LAUNCH_CHECK();
            if (!direct) {
                split_kv_combine_kernel<T, HeadDim, FixedSplits, false>
                    <<<p.batch * p.q_head, HeadDim, 0, stream>>>(p);
                ASTRAI_LAUNCH_CHECK();
            }
        });
    });
}

template <int HeadDim, typename T, bool VarlenQ, bool Fp8>
inline void launch_paged_prefill(const AttentionParams& p, cudaStream_t stream) {
    constexpr int kWarps = 4;
    constexpr int kThreads = kWarps * 32;
    constexpr int kBM = kWarps * 16;
    const int group = p.q_head / p.kv_head;
    const int q_blocks = VarlenQ
                             ? (static_cast<int>(static_cast<int64_t>(p.q_len) * group / kBM) +
                                p.batch)
                             : ((p.q_len * group + kBM - 1) / kBM);
    const int grid_batch = VarlenQ ? 1 : p.batch;

    ASTRAI_BOOL_SWITCH(p.is_causal, Causal, {
        const dim3 grid =
            (Causal && q_blocks <= 65535)
                ? dim3(static_cast<unsigned>(static_cast<int64_t>(grid_batch) * p.kv_head),
                       static_cast<unsigned>(q_blocks), 1u)
                : dim3(static_cast<unsigned>(q_blocks), static_cast<unsigned>(p.kv_head),
                       static_cast<unsigned>(grid_batch));
        ASTRAI_BOOL_SWITCH(p.kv_split_size != 0, FixedSplits, {
            constexpr int kBC =
                FixedSplits ? 16 : (HeadDim == 256 ? 16 : (Causal && HeadDim <= 64 ? 64 : 32));
            ASTRAI_BOOL_SWITCH(p.mask != nullptr, HasMask, {
                paged_prefill_kernel<T, HeadDim, kBC, kWarps, VarlenQ, Fp8, Causal, HasMask,
                                     FixedSplits, false><<<grid, kThreads, 0, stream>>>(p);
            });
        });
    });
    ASTRAI_LAUNCH_CHECK();
}

template <int HeadDim, typename T, bool Fp8, int Warps, int BC, typename Allocate>
inline void launch_paged_multiquery_tiled(
    AttentionParams& p, int packed_rows, cudaStream_t stream, Allocate& allocate) {
    constexpr int kBM = Warps * 16;
    constexpr int kThreads = Warps * 32;
    constexpr int kCtasPerSm = (Warps == 1 && HeadDim <= 128) ? 4 : 2;
    const int q_tiles = (packed_rows + kBM - 1) / kBM;
    configure_kv_splits(p, q_tiles * p.kv_head, kCtasPerSm);
    if (p.waves_per_split >= 0.8f) return launch_paged_prefill<HeadDim, T, false, Fp8>(p, stream);

    const bool direct = p.num_splits == 1;
    allocate(direct);
    if (direct) p.o_part = nullptr;
    const bool flat_z = static_cast<int64_t>(p.batch) * p.kv_head <= 65535;
    const dim3 grid(flat_z ? q_tiles : q_tiles * p.kv_head, p.num_splits,
                    flat_z ? p.batch * p.kv_head : p.batch);
    ASTRAI_BOOL_SWITCH(p.is_causal, Causal, {
        ASTRAI_BOOL_SWITCH(p.mask != nullptr, HasMask, {
            paged_prefill_kernel<T, HeadDim, BC, Warps, false, Fp8, Causal, HasMask, false, true>
                <<<grid, kThreads, 0, stream>>>(p);
        });
    });
    ASTRAI_LAUNCH_CHECK();
    if (!direct) {
        split_kv_combine_kernel<T, HeadDim, false, true>
            <<<p.batch * p.q_len * p.q_head, HeadDim, 0, stream>>>(p);
        ASTRAI_LAUNCH_CHECK();
    }
}

template <int HeadDim, typename T, bool Fp8, typename Allocate>
inline void launch_paged_multiquery(AttentionParams& p, cudaStream_t stream, Allocate& allocate) {
    const int packed_rows = p.q_len * (p.q_head / p.kv_head);
    if (packed_rows <= 16) {
        launch_paged_multiquery_tiled<HeadDim, T, Fp8, 1, 16>(p, packed_rows, stream, allocate);
    } else {
        constexpr int kBC = (HeadDim == 256) ? 16 : 32;
        launch_paged_multiquery_tiled<HeadDim, T, Fp8, 4, kBC>(p, packed_rows, stream, allocate);
    }
}

template <int HeadDim, typename T>
inline void launch_kvcache(AttentionParams& p,
                           bool fp8_cache,
                           cudaStream_t stream,
                           SplitAllocHook alloc) {
    auto allocate = [alloc](bool direct) { alloc.allocate(alloc.ctx, direct); };
    ASTRAI_BOOL_SWITCH(fp8_cache, Fp8, {
        if (!p.cu_seqlens_q && p.q_len == 1)
            return launch_paged_decode<HeadDim, T, Fp8>(p, stream, allocate);
        if (p.cu_seqlens_q) return launch_paged_prefill<HeadDim, T, true, Fp8>(p, stream);
        if (p.kv_split_size || static_cast<int64_t>(p.batch) * p.q_len * p.q_head > INT_MAX)
            return launch_paged_prefill<HeadDim, T, false, Fp8>(p, stream);
        launch_paged_multiquery<HeadDim, T, Fp8>(p, stream, allocate);
    });
}

} // namespace kvcache_detail
} // namespace astrai::attention
