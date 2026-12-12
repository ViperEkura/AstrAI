/*
 * Rotary embedding host entry, C++ autograd, and TORCH_LIBRARY registration.
 * Compiled as pure host C++ (never routed through nvcc).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>

#include <api/native/rotary_emb.h>
#include <api/torch/autograd.h>
#include <api/torch/check.h>

namespace astrai::rotary {
namespace {

RotaryParams
pack_params(const torch::Tensor& x, const torch::Tensor& freqs_cis, const torch::Tensor& out) {
    TensorCheck(x, "x").cuda().dtype(at::kBFloat16);
    TensorCheck(freqs_cis, "freqs_cis").cuda().same_device(x).contiguous().dtype(at::kFloat);
    TORCH_CHECK(x.dim() == 3 || x.dim() == 4, "x must be [tokens, n_heads, head_dim] or "
                                              "[batch, seq_len, n_heads, head_dim]");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous head dimension");
    TORCH_CHECK(freqs_cis.dim() == x.dim(), "freqs_cis rank must match x rank");

    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    TORCH_CHECK(x.size(0) <= kIntMax && (x.dim() == 3 || x.size(1) <= kIntMax),
                "rotary token dimensions exceed int32 kernel indexing");
    const int64_t tokens = x.dim() == 3 ? x.size(0) : x.size(0) * x.size(1);
    const int64_t heads = x.size(x.dim() - 2);
    const int64_t dim = x.size(x.dim() - 1);
    TORCH_CHECK(dim > 0 && dim % 4 == 0, "head_dim must be a positive multiple of 4");
    TORCH_CHECK(tokens <= kIntMax && heads <= kIntMax && dim <= kIntMax && x.numel() <= kIntMax,
                "rotary input exceeds int32 kernel indexing");
    TORCH_CHECK(freqs_cis.size(-2) == dim / 2, "freqs_cis dim/2 mismatch");
    TORCH_CHECK(freqs_cis.size(-1) == 2, "freqs_cis last dim must be 2 [cos, sin]");
    TORCH_CHECK(freqs_cis.size(0) == x.size(0) && (x.dim() == 3 || freqs_cis.size(1) == x.size(1)),
                "freqs_cis token dimensions must match x");
    TORCH_CHECK(freqs_cis.numel() == tokens * dim, "freqs_cis token or rotary dimension mismatch");

    return RotaryParams{
        x.data_ptr(),
        freqs_cis.data_ptr<float>(),
        out.data_ptr(),
        static_cast<int>(tokens),
        static_cast<int>(heads),
        static_cast<int>(dim),
        x.dim() == 4 ? static_cast<int>(x.size(1)) : 0,
        x.stride(0),
        x.stride(1),
        x.stride(-2),
    };
}

torch::Tensor rotary_forward(const torch::Tensor& x, const torch::Tensor& freqs_cis) {
    const at::cuda::OptionalCUDAGuard guard(device_of(x));
    auto out = torch::empty(x.sizes(), x.options());
    const auto p = pack_params(x, freqs_cis, out);
    if (x.numel() > 0) {
        launch_rotary_forward(p, at::cuda::getCurrentCUDAStream().stream());
    }
    return out;
}

torch::Tensor rotary_backward(const torch::Tensor& grad, const torch::Tensor& freqs_cis) {
    const at::cuda::OptionalCUDAGuard guard(device_of(grad));
    auto grad_x = torch::empty(grad.sizes(), grad.options());
    const auto p = pack_params(grad, freqs_cis, grad_x);
    if (grad.numel() > 0) {
        launch_rotary_backward(p, at::cuda::getCurrentCUDAStream().stream());
    }
    return grad_x;
}

struct RotaryEmbAutograd : public torch::autograd::Function<RotaryEmbAutograd> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& x,
                                 const torch::Tensor& freqs_cis) {
        TORCH_CHECK(!freqs_cis.requires_grad(), "CUDA rotary does not support freqs_cis gradients");
        at::AutoDispatchBelowADInplaceOrView guard;
        auto out = rotary_forward(x, freqs_cis);
        ctx->save_for_backward({freqs_cis});
        return out;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        at::AutoDispatchBelowADInplaceOrView guard;
        auto grad =
            grad_outputs[0].stride(-1) == 1 ? grad_outputs[0] : grad_outputs[0].contiguous();
        return {rotary_backward(grad, saved[0]), torch::Tensor()};
    }
};

} // namespace

torch::Tensor rotary_emb_cuda(const torch::Tensor& x, const torch::Tensor& freqs_cis) {
    return rotary_forward(x, freqs_cis);
}

torch::Tensor rotary_emb_autograd(const torch::Tensor& x, const torch::Tensor& freqs_cis) {
    return dispatch_autograd<RotaryEmbAutograd>(rotary_forward, any_requires_grad(x, freqs_cis), x,
                                                freqs_cis);
}

} // namespace astrai::rotary

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("rotary_emb(Tensor x, Tensor freqs_cis) -> Tensor");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("rotary_emb", &astrai::rotary::rotary_emb_cuda);
}

TORCH_LIBRARY_IMPL(astrai, Autograd, m) {
    m.impl("rotary_emb", &astrai::rotary::rotary_emb_autograd);
}
