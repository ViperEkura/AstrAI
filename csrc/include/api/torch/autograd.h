#pragma once
/* Shared C++ autograd dispatch helpers for TORCH_LIBRARY operators (pure host C++). */

#include <ATen/ATen.h>
#include <torch/autograd.h>
#include <torch/types.h>

#include <utility>

namespace astrai {

template <typename... Tensors> inline bool any_requires_grad(const Tensors&... tensors) {
    return (tensors.requires_grad() || ...);
}

/*
 * Fast-path directly to the raw CUDA forward when autograd is inactive or no
 * differentiable input requires grad, avoiding AutogradContext allocation and
 * forward gradient projection under torch.no_grad().
 */
template <typename AutogradFn, typename ForwardFn, typename... Args>
inline torch::Tensor dispatch_autograd(ForwardFn&& forward, bool needs_grad, Args&&... args) {
    if (!at::GradMode::is_enabled() || !needs_grad) {
        at::AutoDispatchBelowADInplaceOrView guard;
        return std::forward<ForwardFn>(forward)(std::forward<Args>(args)...);
    }
    return AutogradFn::apply(std::forward<Args>(args)...);
}

} // namespace astrai
