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
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("attention", &astrai::attention::attention);
    m.impl("attention_varlen", &astrai::attention::attention_varlen);
    m.impl("attention_with_kvcache", &astrai::attention::attention_with_kvcache);
}
