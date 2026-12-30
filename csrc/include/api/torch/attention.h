#pragma once

#include <c10/util/Optional.h>
#include <torch/types.h>

#include <tuple>

namespace astrai::attention {

torch::Tensor attention(torch::Tensor q,
                        torch::Tensor k,
                        torch::Tensor v,
                        c10::optional<torch::Tensor> mask,
                        c10::optional<double> scale,
                        bool is_causal,
                        int64_t kv_split_size);

torch::Tensor attention_varlen(torch::Tensor q,
                               torch::Tensor k,
                               torch::Tensor v,
                               torch::Tensor cu_seqlens_q,
                               c10::optional<torch::Tensor> cu_seqlens_k,
                               bool is_causal,
                               c10::optional<double> scale);

torch::Tensor attention_with_kvcache(torch::Tensor q,
                                     torch::Tensor k_cache,
                                     torch::Tensor v_cache,
                                     torch::Tensor k_new,
                                     torch::Tensor v_new,
                                     torch::Tensor cache_seqlens,
                                     torch::Tensor page_table,
                                     c10::optional<torch::Tensor> cu_seqlens_q,
                                     c10::optional<torch::Tensor> mask,
                                     bool is_causal,
                                     int64_t kv_split_size,
                                     c10::optional<torch::Tensor> o_part,
                                     c10::optional<torch::Tensor> ml_part,
                                     c10::optional<torch::Tensor> output,
                                     double k_scale = 1.0,
                                     double v_scale = 1.0);

void append_kvcache(torch::Tensor k_cache,
                    torch::Tensor v_cache,
                    torch::Tensor k_new,
                    torch::Tensor v_new,
                    torch::Tensor cache_seqlens,
                    torch::Tensor page_table,
                    torch::Tensor cu_seqlens_q,
                    double k_scale = 1.0,
                    double v_scale = 1.0);

std::tuple<torch::Tensor, torch::Tensor> mla_varlen_fwd(torch::Tensor q,
                                                        torch::Tensor k,
                                                        torch::Tensor v,
                                                        torch::Tensor cu_seqlens_qo,
                                                        torch::Tensor cu_seqlens_kv,
                                                        int64_t max_seqlen_qo,
                                                        int64_t max_seqlen_kv,
                                                        bool causal,
                                                        c10::optional<double> softmax_scale,
                                                        bool is_varlen);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mla_varlen_bwd(torch::Tensor do_tensor,
               torch::Tensor q,
               torch::Tensor k,
               torch::Tensor v,
               torch::Tensor out,
               torch::Tensor lse,
               torch::Tensor cu_seqlens_qo,
               torch::Tensor cu_seqlens_kv,
               int64_t max_seqlen_qo,
               int64_t max_seqlen_kv,
               bool causal,
               c10::optional<double> softmax_scale,
               bool is_varlen);

std::tuple<torch::Tensor, torch::Tensor>
mla_with_kvcache(torch::Tensor q,
                 torch::Tensor k_cache,
                 torch::Tensor block_table,
                 torch::Tensor cache_seqlens,
                 int64_t head_dim_v,
                 c10::optional<double> softmax_scale,
                 bool causal,
                 bool enable_batch_invariant,
                 c10::optional<torch::Tensor> new_latent = c10::nullopt,
                 c10::optional<torch::Tensor> o_part = c10::nullopt,
                 c10::optional<torch::Tensor> ml_part = c10::nullopt);

} // namespace astrai::attention
