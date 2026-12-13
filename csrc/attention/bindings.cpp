#include <api/torch/attention.h>
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("attention(Tensor q, Tensor k, Tensor v, Tensor? mask=None, float? scale=None, "
          "bool is_causal=False, int kv_split_size=0) -> Tensor");
    m.def("attention_varlen(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, "
          "Tensor? cu_seqlens_k=None, bool is_causal=False, float? scale=None) -> Tensor");
    m.def("attention_with_kvcache(Tensor q, Tensor(a!) k_cache, Tensor(b!) v_cache, "
          "Tensor k_new, Tensor v_new, Tensor cache_seqlens, Tensor page_table, "
          "Tensor? cu_seqlens_q=None, Tensor? mask=None, bool is_causal=False, "
          "int kv_split_size=0, Tensor(c!)? o_part=None, Tensor(d!)? ml_part=None, "
          "Tensor(e!)? output=None, float k_scale=1.0, float v_scale=1.0) -> Tensor(e!)");
    m.def("mla_varlen_fwd(Tensor(a!) workspace_buffer, Tensor q, Tensor k, Tensor v, "
          "Tensor cu_seqlens_qo, Tensor cu_seqlens_kv, Tensor(b!) out, Tensor(c!) lse, "
          "int mask_mode_code, float softmax_scale, int max_seqlen_qo, int max_seqlen_kv, "
          "bool is_varlen) -> ()");
    m.def("mla_varlen_bwd(Tensor(a!) workspace_buffer, Tensor do_tensor, Tensor q, "
          "Tensor k, Tensor v, Tensor out, Tensor lse, Tensor cu_seqlens_qo, "
          "Tensor cu_seqlens_kv, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, "
          "int mask_mode_code, float softmax_scale, int max_seqlen_qo, int max_seqlen_kv, "
          "bool is_varlen) -> ()");
    m.def("mla_with_kvcache(Tensor q, Tensor(a!) k_cache, Tensor block_table, "
          "Tensor cache_seqlens, int head_dim_v, Tensor? tile_scheduler_metadata, "
          "Tensor? num_splits, float softmax_scale, bool causal, bool enable_batch_invariant, "
          "Tensor? new_latent=None) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("attention", &astrai::attention::attention);
    m.impl("attention_varlen", &astrai::attention::attention_varlen);
    m.impl("attention_with_kvcache", &astrai::attention::attention_with_kvcache);
    m.impl("mla_varlen_fwd", &astrai::attention::mla_varlen_fwd);
    m.impl("mla_varlen_bwd", &astrai::attention::mla_varlen_bwd);
    m.impl("mla_with_kvcache", &astrai::attention::mla_with_kvcache);
}
