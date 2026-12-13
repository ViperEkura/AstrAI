#pragma once

// POD-only header; no CUDA or torch dependencies.
#include <cstdint>

namespace astrai {
namespace attention {

// Standard workspace capacity: decode splits per (batch, q_head).
constexpr int MAX_SPLITS = 128;

/* Converts the softmax scale for exp2: scale_log2 = scale * log2(e). */
constexpr float LOG2E = 1.44269504088896340736f;

/*
 * Shared by contiguous and paged kernels; each call uses one KVSource policy.
 * Void* keeps the POD dtype-agnostic; default initializers keep optional
 * pointers and flags safe. Preserve aggregate/trivially-copyable properties for
 * zero-init, memcpy packing, and by-value kernel arguments.
 */
struct AttentionParams {
    const void* q_ptr = nullptr;
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    const void* new_k_ptr = nullptr;
    const void* new_v_ptr = nullptr;

    void* o_ptr = nullptr;

    // Decode split-KV workspace (FP32 online-softmax accumulators).
    float* o_part = nullptr;
    float* ml_part = nullptr;

    // Packed boundaries for varlen and chunked cache queries.
    const int* cu_seqlens_q = nullptr;
    const int* cu_seqlens_k = nullptr;
    // Paged cache metadata for the current request batch.
    const int* page_table = nullptr;    // [batch, logical blocks] -> physical page
    const int* cache_seqlens = nullptr; // materialized tokens before this step
    const bool* mask = nullptr;

    // Shape
    int batch;
    int q_head;
    int kv_head;
    int head_dim;
    int q_len;  // Per request for regular Q, total tokens for packed Q.
    int kv_len; // KV tokens (dense/varlen) or per-request capacity (cache).

    // Tensor strides.
    int q_b_stride;
    int q_h_stride;
    int q_l_stride;
    int kv_b_stride;
    int kv_h_stride;
    int kv_l_stride;
    int new_kv_token_stride;
    int new_kv_h_stride;

    /*
     * Mask shape in [batch, head, query, key] order, read from the mask tensor.
     * Missing axes have size one. Singleton B/H/Q axes broadcast; query/key
     * sizes bound coverage independently of zero strides from expanded storage.
     */
    int mask_q_size;
    int mask_k_size;
    int mask_b_stride;
    int mask_h_stride;
    int mask_q_stride;

    int page_size = 1;
    int table_stride = 0;
    int num_pages = 0;

    // Launch metadata and attention behavior; the boolean stays last to avoid padding.
    int kv_split_size = 0; // Fixed logical KV segment size, in tokens. Zero selects adaptive.
    int split_stride = MAX_SPLITS; // Partial workspace slots per output row.
    int num_splits = 0;
    float waves_per_split = 0.0f;
    float scale;
    float k_scale = 1.0f;
    float v_scale = 1.0f;
    float k_inv_scale = 1.0f;
    float v_inv_scale = 1.0f;
    bool is_causal = false;
};

/* Dense varlen/fixed-len MLA prefill forward and training backward parameters. */
struct MlaVarlenParams {
    const void* q_ptr = nullptr;
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    void* o_ptr = nullptr;
    float* lse_ptr = nullptr; // [q_head, total_qo] contiguous on token axis (natural log)

    const void* do_ptr = nullptr;
    void* dq_ptr = nullptr;
    void* dk_ptr = nullptr;
    void* dv_ptr = nullptr;
    float* dq_acc_ptr = nullptr; // [total_qo, q_head, head_dim_qk] FP32 scratch
    float* delta_ptr = nullptr;  // [q_head, total_qo] FP32 D_i = sum(O * dO)

    const int* cu_seqlens_qo = nullptr;
    const int* cu_seqlens_kv = nullptr;

    int batch = 0;
    int total_qo = 0;
    int total_kv = 0;
    int q_head = 0;
    int kv_head = 0;
    int head_dim_qk = 0;
    int head_dim_vo = 0;
    int max_seqlen_qo = 0;
    int max_seqlen_kv = 0;

    int64_t q_t_stride = 0;
    int64_t q_h_stride = 0;
    int64_t k_t_stride = 0;
    int64_t k_h_stride = 0;
    int64_t v_t_stride = 0;
    int64_t v_h_stride = 0;
    int64_t o_t_stride = 0;
    int64_t o_h_stride = 0;
    int64_t do_t_stride = 0;
    int64_t do_h_stride = 0;
    int64_t dq_t_stride = 0;
    int64_t dq_h_stride = 0;
    int64_t dk_t_stride = 0;
    int64_t dk_h_stride = 0;
    int64_t dv_t_stride = 0;
    int64_t dv_h_stride = 0;

    float scale = 1.0f;
    bool is_causal = false;
    bool is_varlen = true;
};

/* Multi-batch dense paged FlashMLA decode parameters (MQA h_k = 1). */
struct MlaDecodeParams {
    const void* q_ptr = nullptr;     // [batch, s_q, q_head, head_dim_k]
    const void* k_ptr = nullptr;     // [num_pages, page_size, 1, head_dim_k]
    const void* new_k_ptr = nullptr; // optional [batch, head_dim_k] in-place append
    void* o_ptr = nullptr;           // [batch, s_q, q_head, head_dim_v]
    float* lse_ptr = nullptr;        // [batch, q_head, s_q] natural log

    float* o_part = nullptr;  // [batch, s_q, q_head, num_splits, head_dim_v]
    float* ml_part = nullptr; // [batch, s_q, q_head, num_splits, 2]

    const int* page_table = nullptr;    // [batch, max_pages]
    const int* cache_seqlens = nullptr; // [batch]

    int batch = 0;
    int s_q = 1;
    int q_head = 0;
    int head_dim_k = 0;
    int head_dim_v = 0;
    int num_pages = 0;
    int page_size = 1;
    int max_pages = 0;
    int num_splits = 1;

    int64_t q_b_stride = 0;
    int64_t q_s_stride = 0;
    int64_t q_h_stride = 0;
    int64_t new_k_b_stride = 0;
    int64_t table_b_stride = 0;

    float scale = 1.0f;
    bool is_causal = false;
    bool batch_invariant = false;
};

} // namespace attention
} // namespace astrai
