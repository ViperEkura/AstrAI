/*
 * Rotary embedding host entry, C++ autograd, and TORCH_LIBRARY registration.
 * Compiled as pure host C++ (never routed through nvcc).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>

#include <api/native/rotary_emb.h>
#include <api/torch/autograd.h>
#include <api/torch/check.h>

namespace astrai::rotary {
namespace {

using LaunchFn = void (*)(const RotaryParams&, cudaStream_t);

torch::Tensor ensure_freqs_inner_contiguous(const torch::Tensor& freqs_cis, int64_t dim) {
    const bool inner_ok = freqs_cis.stride(-1) == 1 && (dim == 2 || freqs_cis.stride(-2) == 2);
    return inner_ok ? freqs_cis : freqs_cis.contiguous();
}

torch::Tensor run_rotary(const torch::Tensor& x,
                         const torch::Tensor& freqs_cis,
                         bool interleaved,
                         LaunchFn launch) {
    TensorCheck(x, "x").cuda();
    const DType dtype = to_float_dtype(x.scalar_type(), "rotary_emb");
    TORCH_CHECK(!freqs_cis.requires_grad(), "CUDA rotary does not support freqs_cis gradients");
    TensorCheck(freqs_cis, "freqs_cis").cuda().same_device(x).dtype(at::kFloat);
    TORCH_CHECK(x.dim() == 3 || x.dim() == 4, "x must be [tokens, n_heads, head_dim] or "
                                              "[batch, seq_len, n_heads, head_dim]");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous head dimension");
    TORCH_CHECK(freqs_cis.dim() == x.dim(), "freqs_cis rank must match x rank");

    const int64_t dim = x.size(-1);
    const int64_t heads = x.size(x.dim() - 2);
    TORCH_CHECK(dim > 0 && dim % 2 == 0, "head_dim must be a positive even integer");
    TORCH_CHECK(freqs_cis.size(-2) == dim / 2, "freqs_cis dim/2 mismatch");
    TORCH_CHECK(freqs_cis.size(-1) == 2, "freqs_cis last dim must be 2 [cos, sin]");

    const bool is_4d = x.dim() == 4;
    if (is_4d) {
        TORCH_CHECK((freqs_cis.size(0) == x.size(0) || freqs_cis.size(0) == 1) &&
                        freqs_cis.size(1) == x.size(1),
                    "freqs_cis token dimensions must match x");
    } else {
        TORCH_CHECK(freqs_cis.size(0) == x.size(0), "freqs_cis token dimensions must match x");
    }

    const at::cuda::OptionalCUDAGuard guard(device_of(x));
    auto freqs = ensure_freqs_inner_contiguous(freqs_cis, dim);
    auto out = torch::empty(x.sizes(), x.options());
    if (x.numel() == 0) {
        return out;
    }

    const int64_t batch = is_4d ? x.size(0) : 1;
    const int64_t seq_len = is_4d ? x.size(1) : x.size(0);
    const int64_t stride0 = is_4d ? x.stride(0) : 0;
    const int64_t stride1 = is_4d ? x.stride(1) : x.stride(0);
    const int64_t head_stride = x.stride(x.dim() - 2);
    const int64_t freqs_stride0 = (is_4d && freqs.size(0) != 1) ? freqs.stride(0) : 0;
    const int64_t freqs_stride1 = is_4d ? freqs.stride(1) : freqs.stride(0);

    const RotaryParams p{
        x.data_ptr(),
        freqs.data_ptr<float>(),
        out.data_ptr(),
        batch,
        seq_len,
        heads,
        dim,
        stride0,
        stride1,
        head_stride,
        freqs_stride0,
        freqs_stride1,
        dtype,
        interleaved,
    };
    launch(p, at::cuda::getCurrentCUDAStream().stream());
    return out;
}

torch::Tensor
rotary_forward(const torch::Tensor& x, const torch::Tensor& freqs_cis, bool interleaved) {
    return run_rotary(x, freqs_cis, interleaved, &launch_rotary_forward);
}

torch::Tensor
rotary_backward(const torch::Tensor& grad, const torch::Tensor& freqs_cis, bool interleaved) {
    return run_rotary(grad, freqs_cis, interleaved, &launch_rotary_backward);
}

struct RotaryEmbAutograd : public torch::autograd::Function<RotaryEmbAutograd> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& x,
                                 const torch::Tensor& freqs_cis,
                                 bool interleaved) {
        TORCH_CHECK(!freqs_cis.requires_grad(), "CUDA rotary does not support freqs_cis gradients");
        at::AutoDispatchBelowADInplaceOrView guard;
        auto out = rotary_forward(x, freqs_cis, interleaved);
        ctx->save_for_backward({freqs_cis});
        ctx->saved_data["interleaved"] = interleaved;
        return out;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const bool interleaved = ctx->saved_data["interleaved"].toBool();
        at::AutoDispatchBelowADInplaceOrView guard;
        auto grad =
            grad_outputs[0].stride(-1) == 1 ? grad_outputs[0] : grad_outputs[0].contiguous();
        return {rotary_backward(grad, saved[0], interleaved), torch::Tensor(), torch::Tensor()};
    }
};

} // namespace

torch::Tensor
rotary_emb_cuda(const torch::Tensor& x, const torch::Tensor& freqs_cis, bool interleaved) {
    return rotary_forward(x, freqs_cis, interleaved);
}

torch::Tensor
rotary_emb_autograd(const torch::Tensor& x, const torch::Tensor& freqs_cis, bool interleaved) {
    return dispatch_autograd<RotaryEmbAutograd>(rotary_forward, any_requires_grad(x, freqs_cis), x,
                                                freqs_cis, interleaved);
}

} // namespace astrai::rotary

TORCH_LIBRARY_FRAGMENT(astrai, m) {
    m.def("rotary_emb(Tensor x, Tensor freqs_cis, bool interleaved=True) -> Tensor");
}

TORCH_LIBRARY_IMPL(astrai, CUDA, m) {
    m.impl("rotary_emb", &astrai::rotary::rotary_emb_cuda);
}

TORCH_LIBRARY_IMPL(astrai, Autograd, m) {
    m.impl("rotary_emb", &astrai::rotary::rotary_emb_autograd);
}
