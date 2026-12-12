/*
 * SwiGLU host entry, C++ autograd, and TORCH_LIBRARY registration.
 * Compiled as pure host C++ (never routed through nvcc).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <tuple>

#include <api/native/swiglu.h>
#include <api/torch/autograd.h>
#include <api/torch/check.h>

namespace astrai::swiglu {
namespace {

DType check_inputs(const torch::Tensor& up, const torch::Tensor& gate) {
    TensorCheck(up, "up").cuda().contiguous();
    TensorCheck(gate, "gate").cuda().same_device(up).same_shape(up).same_dtype(up).contiguous();
    return to_float_dtype(up.scalar_type(), "SwiGLU");
}

torch::Tensor swiglu_forward(const torch::Tensor& up, const torch::Tensor& gate) {
    const DType dtype = check_inputs(up, gate);
    const at::cuda::OptionalCUDAGuard guard(device_of(up));
    auto out = torch::empty_like(up);
    if (up.numel() > 0) {
        SwiGLUForwardParams p{up.data_ptr(), gate.data_ptr(), out.data_ptr(), up.numel(), dtype};
        launch_swiglu_forward(p, at::cuda::getCurrentCUDAStream().stream());
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor>
swiglu_backward(const torch::Tensor& grad, const torch::Tensor& up, const torch::Tensor& gate) {
    const DType dtype = check_inputs(up, gate);
    TensorCheck(grad, "grad").cuda().same_device(up).same_shape(up).same_dtype(up).contiguous();
    const at::cuda::OptionalCUDAGuard guard(device_of(up));
    auto grad_up = torch::empty_like(up);
    auto grad_gate = torch::empty_like(gate);
    if (up.numel() > 0) {
        SwiGLUBackwardParams p{
            grad.data_ptr(),      up.data_ptr(), gate.data_ptr(), grad_up.data_ptr(),
            grad_gate.data_ptr(), up.numel(),    dtype,
        };
        launch_swiglu_backward(p, at::cuda::getCurrentCUDAStream().stream());
    }
    return {grad_up, grad_gate};
}

struct SwiGLUAutograd : public torch::autograd::Function<SwiGLUAutograd> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& up,
                                 const torch::Tensor& gate) {
        ctx->saved_data["need_up"] = up.requires_grad();
        ctx->saved_data["need_gate"] = gate.requires_grad();
        at::AutoDispatchBelowADInplaceOrView guard;
        auto out = swiglu_forward(up, gate);
        ctx->save_for_backward({up, gate});
        return out;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const bool need_up = ctx->saved_data["need_up"].toBool();
        const bool need_gate = ctx->saved_data["need_gate"].toBool();
        at::AutoDispatchBelowADInplaceOrView guard;
        auto [grad_up, grad_gate] =
            swiglu_backward(grad_outputs[0].contiguous(), saved[0], saved[1]);
        return {
            need_up ? grad_up : torch::Tensor(),
            need_gate ? grad_gate : torch::Tensor(),
        };
    }
};

} // namespace

torch::Tensor swiglu_cuda(const torch::Tensor& up, const torch::Tensor& gate) {
    return swiglu_forward(up, gate);
}

torch::Tensor swiglu_autograd(const torch::Tensor& up, const torch::Tensor& gate) {
    return dispatch_autograd<SwiGLUAutograd>(swiglu_forward, any_requires_grad(up, gate), up, gate);
}

} // namespace astrai::swiglu

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("swiglu(Tensor up, Tensor gate) -> Tensor");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("swiglu", &astrai::swiglu::swiglu_cuda);
}

TORCH_LIBRARY_IMPL(astrai, Autograd, m) {
    m.impl("swiglu", &astrai::swiglu::swiglu_autograd);
}
