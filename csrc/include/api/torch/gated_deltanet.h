/*
 * GDN Torch-side entry points.
 *
 * The registered operator surface is the two operators ``gated_deltanet_fwd``
 * and ``gated_deltanet_bwd``.  ``fwd`` dispatches three modes of the same
 * operator: preparation, fused chunk forward (with C++ autograd), and the
 * single-token step.  The extra optional arguments only exist so the fused
 * paths can share that one entry instead of registering separate operators.
 */

#pragma once

#include <c10/util/Optional.h>
#include <torch/types.h>

#include <tuple>

namespace astrai::gdn {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gated_deltanet_fwd_prep(torch::Tensor q,
                        torch::Tensor k,
                        torch::Tensor v,
                        torch::Tensor g,
                        torch::Tensor beta,
                        double eps,
                        int64_t chunk);

std::tuple<torch::Tensor, torch::Tensor> gated_deltanet_step(torch::Tensor q,
                                                             torch::Tensor k,
                                                             torch::Tensor v,
                                                             torch::Tensor g,
                                                             torch::Tensor beta,
                                                             torch::Tensor state,
                                                             double scale);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gated_deltanet_bwd(torch::Tensor q,
                   torch::Tensor k,
                   torch::Tensor v_new,
                   torch::Tensor h,
                   torch::Tensor g,
                   torch::Tensor do_grad,
                   double scale);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gated_deltanet_fwd_cuda(const torch::Tensor& q,
                        const torch::Tensor& k,
                        const torch::Tensor& v,
                        const torch::Tensor& g,
                        const torch::Tensor& beta,
                        double eps,
                        int64_t chunk,
                        const c10::optional<torch::Tensor>& initial_state,
                        bool output_final_state,
                        double scale,
                        int64_t mode,
                        const c10::optional<torch::Tensor>& cu_seqlens);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gated_deltanet_fwd_autograd(const torch::Tensor& q,
                            const torch::Tensor& k,
                            const torch::Tensor& v,
                            const torch::Tensor& g,
                            const torch::Tensor& beta,
                            double eps,
                            int64_t chunk,
                            const c10::optional<torch::Tensor>& initial_state,
                            bool output_final_state,
                            double scale,
                            int64_t mode,
                            const c10::optional<torch::Tensor>& cu_seqlens);

} // namespace astrai::gdn
