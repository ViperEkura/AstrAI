/*
 * Gated DeltaNet forward host entry and C++ autograd (pure host C++).
 *
 * The registered surface is the two operators gated_deltanet_fwd and
 * gated_deltanet_bwd defined in bindings.cpp.  This file implements fwd's
 * prep / fused chunk / single-token step modes and the chunk autograd pass;
 * the stages (WY transform, chunk recurrence, output, and the backward mirrors)
 * are internal helpers launched in sequence here.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/autograd.h>

#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

#include <api/native/gated_deltanet.h>
#include <api/torch/autograd.h>
#include <api/torch/check.h>
#include <api/torch/gated_deltanet.h>

namespace astrai::gdn {
namespace {

constexpr int kD = 128;
constexpr int kC = 64;

struct Geometry {
    int batch;
    int heads;
    int seq;
};

Geometry validate_chunk(const torch::Tensor& q,
                        const torch::Tensor& k,
                        const torch::Tensor& v,
                        const torch::Tensor& g,
                        const torch::Tensor& beta,
                        const torch::Tensor& initial_state) {
    TensorCheck(q, "q").cuda().dtype(at::kBFloat16).dim(4);
    TensorCheck(k, "k").cuda().same_device(q).dtype(at::kBFloat16).same_shape(q);
    TensorCheck(v, "v").cuda().same_device(q).dtype(at::kBFloat16).same_shape(q);
    const int64_t batch = q.size(0);
    const int64_t seq = q.size(1);
    const int64_t heads = q.size(2);
    TORCH_CHECK(batch > 0 && heads > 0 && seq > 0 && q.size(3) == kD,
                "Gated DeltaNet chunk expects [B, T, H, 128] tensors");
    TORCH_CHECK(seq % kC == 0,
                "Gated DeltaNet chunk sequence length must be a multiple of 64");
    TORCH_CHECK(q.numel() <= std::numeric_limits<int>::max(),
                "Gated DeltaNet chunk input exceeds int32 kernel indexing");
    for (const auto* named : {&q, &k, &v}) {
        TORCH_CHECK(named->stride(1) == 1 && named->stride(3) == seq &&
                        named->stride(2) == seq * kD,
                    "q/k/v must carry the projection layout ([B, T, H, D] with the "
                    "token axis contiguous)");
    }
    for (const auto* named : {&g, &beta}) {
        TensorCheck(*named, "g/beta")
            .cuda()
            .same_device(q)
            .dtype(at::kFloat)
            .dim(3)
            .contiguous();
        TORCH_CHECK(named->size(0) == batch && named->size(1) == seq &&
                        named->size(2) == heads,
                    "g/beta must be [B, T, H] matching the projections");
    }
    if (initial_state.defined() && initial_state.numel() > 0) {
        TensorCheck(initial_state, "initial_state")
            .cuda()
            .same_device(q)
            .dtype(at::kFloat)
            .contiguous();
        TORCH_CHECK(initial_state.dim() == 4 && initial_state.size(0) == batch &&
                        initial_state.size(1) == heads && initial_state.size(2) == kD &&
                        initial_state.size(3) == kD,
                    "initial_state must be [B, H, 128, 128] float32");
    }
    return {static_cast<int>(batch), static_cast<int>(heads), static_cast<int>(seq)};
}

struct Packed {
    torch::Tensor cu;
    torch::Tensor offsets;
    torch::Tensor chunk_token;
    torch::Tensor chunk_rows;
    int docs;
    int nt;
    const int* cu_ptr() const { return cu.data_ptr<int>(); }
    const int* offsets_ptr() const { return offsets.data_ptr<int>(); }
    const int* token_ptr() const { return chunk_token.data_ptr<int>(); }
    const int* rows_ptr() const { return chunk_rows.data_ptr<int>(); }
};

torch::Tensor normalize_cu_seqlens(const c10::optional<torch::Tensor>& cu,
                                   const torch::Tensor& ref) {
    TORCH_CHECK(cu.has_value(), "packed Gated DeltaNet requires cu_seqlens");
    TensorCheck(*cu, "cu_seqlens")
        .cuda()
        .same_device(ref)
        .dim(1)
        .dtypes({at::kInt, at::kLong});
    TORCH_CHECK(cu->size(0) >= 2, "cu_seqlens must carry at least one document");
    if (cu->scalar_type() == at::kInt) return cu->contiguous();
    return cu->to(at::kInt).contiguous();
}

Packed make_packed(const torch::Tensor& cu, int64_t seq, const torch::Tensor& ref) {
    const int docs = static_cast<int>(cu.size(0) - 1);
    const int64_t nt = (seq + kC - 1) / kC + docs;
    auto offsets = torch::empty({docs + 1}, cu.options());
    auto chunk_token = torch::empty({nt}, cu.options());
    auto chunk_rows = torch::empty({nt}, cu.options());
    PackedMetaParams p{};
    p.cu_seqlens = cu.data_ptr<int>();
    p.chunk_offsets = offsets.data_ptr<int>();
    p.chunk_token = chunk_token.data_ptr<int>();
    p.chunk_rows = chunk_rows.data_ptr<int>();
    p.docs = docs;
    p.nt = static_cast<int>(nt);
    p.total_tokens = static_cast<int>(seq);
    launch_gdn_packed_meta(p, at::cuda::getCurrentCUDAStream().stream());
    return {cu, offsets, chunk_token, chunk_rows, docs, static_cast<int>(nt)};
}

Geometry validate_packed(const torch::Tensor& q,
                         const torch::Tensor& k,
                         const torch::Tensor& v,
                         const torch::Tensor& g,
                         const torch::Tensor& beta,
                         const torch::Tensor& cu,
                         const torch::Tensor& initial_state) {
    TensorCheck(q, "q").cuda().dtype(at::kBFloat16).dim(4);
    TensorCheck(k, "k").cuda().same_device(q).dtype(at::kBFloat16).same_shape(q);
    TensorCheck(v, "v").cuda().same_device(q).dtype(at::kBFloat16).same_shape(q);
    const int64_t batch = q.size(0);
    const int64_t seq = q.size(1);
    const int64_t heads = q.size(2);
    TORCH_CHECK(batch > 0 && heads > 0 && seq > 0 && q.size(3) == kD,
                "packed Gated DeltaNet expects [B, T, H, 128] tensors");
    TORCH_CHECK(q.numel() <= std::numeric_limits<int>::max(),
                "packed Gated DeltaNet input exceeds int32 kernel indexing");
    for (const auto* named : {&q, &k, &v}) {
        TORCH_CHECK(named->stride(1) == 1 && named->stride(3) == seq &&
                        named->stride(2) == seq * kD,
                    "q/k/v must carry the projection layout ([B, T, H, D] with the "
                    "token axis contiguous)");
    }
    for (const auto* named : {&g, &beta}) {
        TensorCheck(*named, "g/beta")
            .cuda()
            .same_device(q)
            .dtype(at::kFloat)
            .dim(3)
            .contiguous();
        TORCH_CHECK(named->size(0) == batch && named->size(1) == seq &&
                        named->size(2) == heads,
                    "g/beta must be [B, T, H] matching the projections");
    }
    const int64_t docs = cu.size(0) - 1;
    if (initial_state.defined() && initial_state.numel() > 0) {
        TensorCheck(initial_state, "initial_state")
            .cuda()
            .same_device(q)
            .dtype(at::kFloat)
            .contiguous();
        TORCH_CHECK(initial_state.dim() == 5 && initial_state.size(0) == batch &&
                        initial_state.size(1) == docs && initial_state.size(2) == heads &&
                        initial_state.size(3) == kD && initial_state.size(4) == kD,
                    "packed initial_state must be [B, docs, H, 128, 128] float32");
    }
    return {static_cast<int>(batch), static_cast<int>(heads), static_cast<int>(seq)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
packed_prep_host(const torch::Tensor& q,
                 const torch::Tensor& k,
                 const torch::Tensor& v,
                 const torch::Tensor& g,
                 const torch::Tensor& beta,
                 const Packed& pk) {
    const int64_t batch = q.size(0);
    const int64_t seq = q.size(1);
    const int64_t heads = q.size(2);
    auto qh = torch::empty({batch, heads, seq, kD}, q.options());
    auto kh = torch::empty_like(qh);
    auto vh = torch::empty_like(qh);
    auto gh = torch::empty({batch, heads, seq}, g.options());
    auto bh = torch::empty_like(gh);
    PackedPrepParams p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.v = v.data_ptr();
    p.g = g.data_ptr<float>();
    p.beta = beta.data_ptr<float>();
    p.qh = qh.data_ptr();
    p.kh = kh.data_ptr();
    p.vh = vh.data_ptr();
    p.gh = gh.data_ptr<float>();
    p.beta_h = bh.data_ptr<float>();
    p.q_batch_stride = q.stride(0);
    p.k_batch_stride = k.stride(0);
    p.v_batch_stride = v.stride(0);
    p.chunk_token = pk.token_ptr();
    p.chunk_rows = pk.rows_ptr();
    p.batch = static_cast<int>(batch);
    p.heads = static_cast<int>(heads);
    p.seq = static_cast<int>(seq);
    p.nt = pk.nt;
    p.eps = 1e-6f;
    launch_gdn_packed_prep(p, at::cuda::getCurrentCUDAStream().stream());
    return {qh, kh, vh, gh, bh};
}

std::tuple<torch::Tensor, torch::Tensor> wy_fwd_host(const torch::Tensor& k,
                                                     const torch::Tensor& beta,
                                                     const torch::Tensor& g,
                                                     const Packed* pk = nullptr) {
    const int64_t batch = k.size(0);
    const int64_t heads = k.size(1);
    const int64_t nt = pk ? pk->nt : k.size(2) / kC;
    auto aw = torch::empty({batch, heads, nt, kC, kC}, k.options());
    auto au = torch::empty_like(aw);
    WyFwdParams p{};
    p.k = k.data_ptr();
    p.beta = beta.data_ptr<float>();
    p.g = g.data_ptr<float>();
    p.aw = aw.data_ptr();
    p.au = au.data_ptr();
    p.batch = static_cast<int>(batch);
    p.heads = static_cast<int>(heads);
    p.seq = static_cast<int>(k.size(2));
    p.nt = static_cast<int>(nt);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_wy_fwd(p, at::cuda::getCurrentCUDAStream().stream());
    return {aw, au};
}

std::tuple<torch::Tensor, torch::Tensor> factors_fwd_host(const torch::Tensor& k,
                                                          const torch::Tensor& v,
                                                          const torch::Tensor& beta,
                                                          const torch::Tensor& aw,
                                                          const torch::Tensor& au,
                                                          const Packed* pk = nullptr) {
    auto w = torch::empty_like(k);
    auto u = torch::empty_like(v);
    WuFwdParams p{};
    p.k = k.data_ptr();
    p.v = v.data_ptr();
    p.beta = beta.data_ptr<float>();
    p.aw = aw.data_ptr();
    p.au = au.data_ptr();
    p.w = w.data_ptr();
    p.u = u.data_ptr();
    p.batch = static_cast<int>(k.size(0));
    p.heads = static_cast<int>(k.size(1));
    p.seq = static_cast<int>(k.size(2));
    p.nt = pk ? pk->nt : static_cast<int>(k.size(2) / kC);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_wu_fwd(p, at::cuda::getCurrentCUDAStream().stream());
    return {w, u};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> recurrence_fwd_host(
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& u,
    const torch::Tensor& g,
    const torch::Tensor& h0,
    bool want_final_state,
    const Packed* pk = nullptr) {
    const int64_t batch = k.size(0);
    const int64_t heads = k.size(1);
    const int64_t seq = k.size(2);
    const int64_t nt = pk ? pk->nt : seq / kC;
    auto h = torch::empty({batch, heads, nt, kD, kD}, k.options());
    auto v_new = torch::empty_like(k);
    torch::Tensor ht;
    if (want_final_state) {
        if (pk)
            ht = torch::empty({batch, pk->docs, heads, kD, kD},
                              k.options().dtype(torch::kFloat32));
        else
            ht = torch::empty({batch, heads, kD, kD}, k.options().dtype(torch::kFloat32));
    }
    FwdHParams p{};
    p.k = k.data_ptr();
    p.w = w.data_ptr();
    p.u = u.data_ptr();
    p.g = g.data_ptr<float>();
    p.h0 = (h0.defined() && h0.numel() > 0) ? h0.data_ptr() : nullptr;
    p.ht = ht.defined() ? ht.data_ptr() : nullptr;
    p.h = h.data_ptr();
    p.v_new = v_new.data_ptr();
    p.batch = static_cast<int>(batch);
    p.heads = static_cast<int>(heads);
    p.seq = static_cast<int>(seq);
    p.nt = static_cast<int>(nt);
    p.docs = pk ? pk->docs : 1;
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    p.chunk_offsets = pk ? pk->offsets_ptr() : nullptr;
    launch_gdn_fwd_h(p, at::cuda::getCurrentCUDAStream().stream());
    return {h, v_new, ht};
}

torch::Tensor output_fwd_host(const torch::Tensor& q,
                              const torch::Tensor& k,
                              const torch::Tensor& v_new,
                              const torch::Tensor& h,
                              const torch::Tensor& g,
                              const Packed* pk = nullptr) {
    const int64_t batch = q.size(0);
    const int64_t heads = q.size(1);
    const int64_t seq = q.size(2);
    auto o = torch::empty({batch, seq, heads, kD}, q.options());
    FwdOParams p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.v_new = v_new.data_ptr();
    p.h = h.data_ptr();
    p.g = g.data_ptr<float>();
    p.o = o.data_ptr();
    p.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kD)));
    p.batch = static_cast<int>(batch);
    p.heads = static_cast<int>(heads);
    p.seq = static_cast<int>(seq);
    p.nt = pk ? pk->nt : static_cast<int>(seq / kC);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_fwd_o(p, at::cuda::getCurrentCUDAStream().stream());
    return o;
}

struct ChunkFwd {
    torch::Tensor o;
    torch::Tensor final_state;
    torch::Tensor aw;
    torch::Tensor au;
};

ChunkFwd chunk_forward_all(const torch::Tensor& q,
                           const torch::Tensor& k,
                           const torch::Tensor& v,
                           const torch::Tensor& g,
                           const torch::Tensor& beta,
                           const torch::Tensor& initial_state,
                           const Packed* pk = nullptr) {
    auto prep = pk ? packed_prep_host(q, k, v, g, beta, *pk)
                   : gated_deltanet_fwd_prep(q, k, v, g, beta, 1e-6, kC);
    const torch::Tensor& qh = std::get<0>(prep);
    const torch::Tensor& kh = std::get<1>(prep);
    const torch::Tensor& vh = std::get<2>(prep);
    const torch::Tensor& gh = std::get<3>(prep);
    const torch::Tensor& bh = std::get<4>(prep);
    auto wy = wy_fwd_host(kh, bh, gh, pk);
    const torch::Tensor& aw = std::get<0>(wy);
    const torch::Tensor& au = std::get<1>(wy);
    auto factors = factors_fwd_host(kh, vh, bh, aw, au, pk);
    const torch::Tensor& w = std::get<0>(factors);
    const torch::Tensor& u = std::get<1>(factors);
    auto rec = recurrence_fwd_host(kh, w, u, gh, initial_state, true, pk);
    const torch::Tensor& h = std::get<0>(rec);
    const torch::Tensor& v_new = std::get<1>(rec);
    const torch::Tensor& final_state = std::get<2>(rec);
    auto o = output_fwd_host(qh, kh, v_new, h, gh, pk);
    return {o, final_state, aw, au};
}

torch::Tensor bwd_dv_local_host(const torch::Tensor& q,
                                const torch::Tensor& k,
                                const torch::Tensor& g,
                                const torch::Tensor& do_tm,
                                const Packed* pk = nullptr) {
    auto dv = torch::empty_like(q);
    BwdDvLocalParams p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.g = g.data_ptr<float>();
    p.do_tm = do_tm.data_ptr();
    p.dv = dv.data_ptr();
    p.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kD)));
    p.batch = static_cast<int>(q.size(0));
    p.heads = static_cast<int>(q.size(1));
    p.seq = static_cast<int>(q.size(2));
    p.nt = pk ? pk->nt : static_cast<int>(q.size(2) / kC);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_bwd_dv_local(p, at::cuda::getCurrentCUDAStream().stream());
    return dv;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bwd_dhu_host(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& g,
    const torch::Tensor& dht,
    const torch::Tensor& do_tm,
    const torch::Tensor& dv_local,
    bool has_initial_state,
    const Packed* pk = nullptr) {
    const int64_t batch = q.size(0);
    const int64_t heads = q.size(1);
    const int64_t seq = q.size(2);
    const int64_t nt = pk ? pk->nt : seq / kC;
    auto dh = torch::empty({batch, heads, nt, kD, kD}, q.options());
    auto dv_new = torch::empty_like(q);
    torch::Tensor dh0;
    if (has_initial_state) {
        if (pk)
            dh0 = torch::empty({batch, pk->docs, heads, kD, kD},
                               q.options().dtype(torch::kFloat32));
        else
            dh0 = torch::empty({batch, heads, kD, kD}, q.options().dtype(torch::kFloat32));
    }
    BwdDhuParams p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.w = w.data_ptr();
    p.g = g.data_ptr<float>();
    p.dht = (dht.defined() && dht.numel() > 0) ? dht.data_ptr<float>() : nullptr;
    p.do_tm = do_tm.data_ptr();
    p.dv_local = dv_local.data_ptr();
    p.dh = dh.data_ptr();
    p.dh0 = dh0.defined() ? dh0.data_ptr<float>() : nullptr;
    p.dv_new = dv_new.data_ptr();
    p.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kD)));
    p.batch = static_cast<int>(batch);
    p.heads = static_cast<int>(heads);
    p.seq = static_cast<int>(seq);
    p.nt = static_cast<int>(nt);
    p.docs = pk ? pk->docs : 1;
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    p.chunk_offsets = pk ? pk->offsets_ptr() : nullptr;
    launch_gdn_bwd_dhu(p, at::cuda::getCurrentCUDAStream().stream());
    return {dh, dh0, dv_new};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> bwd_dqkwg_host(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v_new,
    const torch::Tensor& w,
    const torch::Tensor& g,
    const torch::Tensor& h,
    const torch::Tensor& dh,
    const torch::Tensor& do_tm,
    const torch::Tensor& dv,
    const Packed* pk = nullptr) {
    const int64_t batch = q.size(0);
    const int64_t heads = q.size(1);
    const int64_t seq = q.size(2);
    auto dq = torch::empty_like(q);
    auto dk = torch::empty_like(k);
    auto dw = torch::empty_like(w);
    auto dg = torch::empty({2, batch, heads, seq}, q.options().dtype(torch::kFloat32));
    BwdDqkwgParams p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.v_new = v_new.data_ptr();
    p.w = w.data_ptr();
    p.g = g.data_ptr<float>();
    p.h = h.data_ptr();
    p.dh = dh.data_ptr();
    p.do_tm = do_tm.data_ptr();
    p.dv = dv.data_ptr();
    p.dq = dq.data_ptr();
    p.dk = dk.data_ptr();
    p.dw = dw.data_ptr();
    p.dg = dg.data_ptr<float>();
    p.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kD)));
    p.batch = static_cast<int>(batch);
    p.heads = static_cast<int>(heads);
    p.seq = static_cast<int>(seq);
    p.nt = pk ? pk->nt : static_cast<int>(seq / kC);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_bwd_dqkwg(p, at::cuda::getCurrentCUDAStream().stream());
    return {dq, dk, dw, dg};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> wy_bwd_host(
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& beta,
    const torch::Tensor& g,
    const torch::Tensor& aw,
    const torch::Tensor& au,
    const torch::Tensor& dw,
    const torch::Tensor& du,
    const Packed* pk = nullptr) {
    auto dk = torch::empty_like(k);
    auto dv = torch::empty_like(v);
    auto dbeta = torch::empty({k.size(0), k.size(1), k.size(2)},
                              k.options().dtype(torch::kFloat32));
    auto dg = torch::empty_like(dbeta);
    WyBwdParams p{};
    p.k = k.data_ptr();
    p.v = v.data_ptr();
    p.beta = beta.data_ptr<float>();
    p.g = g.data_ptr<float>();
    p.aw = aw.data_ptr();
    p.au = au.data_ptr();
    p.dw = dw.data_ptr();
    p.du = du.data_ptr();
    p.dk = dk.data_ptr();
    p.dv = dv.data_ptr();
    p.dbeta = dbeta.data_ptr<float>();
    p.dg = dg.data_ptr<float>();
    p.batch = static_cast<int>(k.size(0));
    p.heads = static_cast<int>(k.size(1));
    p.seq = static_cast<int>(k.size(2));
    p.nt = pk ? pk->nt : static_cast<int>(k.size(2) / kC);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_wy_bwd(p, at::cuda::getCurrentCUDAStream().stream());
    return {dk, dv, dbeta, dg};
}

std::tuple<torch::Tensor, torch::Tensor> bwd_gates_host(const torch::Tensor& dg_part,
                                                        const torch::Tensor& dbeta,
                                                        const Packed* pk = nullptr) {
    const int64_t batch = dg_part.size(1);
    const int64_t heads = dg_part.size(2);
    const int64_t seq = dg_part.size(3);
    auto dg_out = torch::empty({batch, seq, heads}, dg_part.options());
    auto dbeta_out = torch::empty_like(dg_out);
    BwdGatesParams p{};
    p.dg_part = dg_part.data_ptr<float>();
    p.dbeta = dbeta.data_ptr<float>();
    p.dg_out = dg_out.data_ptr<float>();
    p.dbeta_out = dbeta_out.data_ptr<float>();
    p.batch = static_cast<int>(batch);
    p.heads = static_cast<int>(heads);
    p.seq = static_cast<int>(seq);
    p.nt = pk ? pk->nt : static_cast<int>(seq / kC);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_bwd_gates(p, at::cuda::getCurrentCUDAStream().stream());
    return {dg_out, dbeta_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bwd_prep_host(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& dq,
    const torch::Tensor& dk,
    const torch::Tensor& dv,
    const Packed* pk = nullptr) {
    auto dq_out = torch::empty_strided(q.sizes(), q.strides(), q.options());
    auto dk_out = torch::empty_strided(k.sizes(), k.strides(), k.options());
    auto dv_out = torch::empty_strided(v.sizes(), v.strides(), v.options());
    BwdPrepParams p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.v = v.data_ptr();
    p.dq = dq.data_ptr();
    p.dk = dk.data_ptr();
    p.dv = dv.data_ptr();
    p.dq_out = dq_out.data_ptr();
    p.dk_out = dk_out.data_ptr();
    p.dv_out = dv_out.data_ptr();
    p.q_batch_stride = q.stride(0);
    p.k_batch_stride = k.stride(0);
    p.v_batch_stride = v.stride(0);
    p.dq_batch_stride = dq_out.stride(0);
    p.dk_batch_stride = dk_out.stride(0);
    p.dv_batch_stride = dv_out.stride(0);
    p.batch = static_cast<int>(q.size(0));
    p.heads = static_cast<int>(q.size(2));
    p.seq = static_cast<int>(q.size(1));
    p.eps = 1e-6f;
    p.nt = pk ? pk->nt : static_cast<int>(q.size(1) / kC);
    p.chunk_token = pk ? pk->token_ptr() : nullptr;
    p.chunk_rows = pk ? pk->rows_ptr() : nullptr;
    launch_gdn_bwd_prep(p, at::cuda::getCurrentCUDAStream().stream());
    return {dq_out, dk_out, dv_out};
}

struct GdnFwdAutograd : public torch::autograd::Function<GdnFwdAutograd> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& q,
        const torch::Tensor& k,
        const torch::Tensor& v,
        const torch::Tensor& g,
        const torch::Tensor& beta,
        const torch::Tensor& initial_state) {
        at::AutoDispatchBelowADInplaceOrView guard;
        const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
        validate_chunk(q, k, v, g, beta, initial_state);
        auto result = chunk_forward_all(q, k, v, g, beta, initial_state);
        ctx->save_for_backward({q, k, v, g, beta, result.aw, result.au, initial_state});
        ctx->saved_data["has_initial_state"] = initial_state.defined() && initial_state.numel() > 0;
        auto dummy = torch::empty({0}, q.options());
        return {result.o, result.final_state, dummy, dummy, dummy};
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        at::AutoDispatchBelowADInplaceOrView guard;
        auto saved = ctx->get_saved_variables();
        const torch::Tensor& q = saved[0];
        const torch::Tensor& k = saved[1];
        const torch::Tensor& v = saved[2];
        const torch::Tensor& g = saved[3];
        const torch::Tensor& beta = saved[4];
        const torch::Tensor& aw = saved[5];
        const torch::Tensor& au = saved[6];
        const torch::Tensor& initial_state = saved[7];
        const bool has_initial_state = ctx->saved_data["has_initial_state"].toBool();
        const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
        const torch::Tensor do_tm = grad_outputs[0].contiguous();
        torch::Tensor dht;
        if (grad_outputs.size() > 1 && grad_outputs[1].defined() &&
            grad_outputs[1].numel() > 0) {
            dht = grad_outputs[1].contiguous();
        }

        // Recompute the prepared tensors and forward intermediates needed by
        // the backward stages (the same recompute strategy as FLA).
        auto prep = gated_deltanet_fwd_prep(q, k, v, g, beta, 1e-6, kC);
        const torch::Tensor& qh = std::get<0>(prep);
        const torch::Tensor& kh = std::get<1>(prep);
        const torch::Tensor& vh = std::get<2>(prep);
        const torch::Tensor& gh = std::get<3>(prep);
        const torch::Tensor& bh = std::get<4>(prep);
        auto factors = factors_fwd_host(kh, vh, bh, aw, au);
        const torch::Tensor& w = std::get<0>(factors);
        const torch::Tensor& u = std::get<1>(factors);
        auto rec = recurrence_fwd_host(
            kh, w, u, gh, has_initial_state ? initial_state : torch::Tensor(), false);
        const torch::Tensor& h = std::get<0>(rec);
        const torch::Tensor& v_new = std::get<1>(rec);

        auto dv_local = bwd_dv_local_host(qh, kh, gh, do_tm);
        auto dhu = bwd_dhu_host(qh, kh, w, gh, dht, do_tm, dv_local, has_initial_state);
        const torch::Tensor& dh = std::get<0>(dhu);
        const torch::Tensor& dh0 = std::get<1>(dhu);
        const torch::Tensor& dv_new = std::get<2>(dhu);
        auto qkwg = bwd_dqkwg_host(qh, kh, v_new, w, gh, h, dh, do_tm, dv_new);
        const torch::Tensor& dq = std::get<0>(qkwg);
        const torch::Tensor& dk1 = std::get<1>(qkwg);
        const torch::Tensor& dw = std::get<2>(qkwg);
        auto wy_bwd = wy_bwd_host(kh, vh, bh, gh, aw, au, dw, dv_new);
        const torch::Tensor& dk2 = std::get<0>(wy_bwd);
        const torch::Tensor& dv_orig = std::get<1>(wy_bwd);
        const torch::Tensor& dbeta = std::get<2>(wy_bwd);
        const torch::Tensor& dg2 = std::get<3>(wy_bwd);

        // Fold the WY-representation gate gradient into the first K-tile
        // partial; bwd_gates sums the two tiles and reverse-scans the chunk.
        torch::Tensor dg_part = std::get<3>(qkwg);
        dg_part.index({0}).add_(dg2);
        auto gates = bwd_gates_host(dg_part, dbeta);
        const torch::Tensor& dg_raw = std::get<0>(gates);
        const torch::Tensor& dbeta_raw = std::get<1>(gates);

        auto dk_total = std::get<1>(qkwg).add(dk2);
        auto prep_bwd = bwd_prep_host(q, k, v, dq, dk_total, dv_orig);
        torch::Tensor grad_state;
        if (has_initial_state && ctx->needs_input_grad(5)) grad_state = dh0;
        return {std::get<0>(prep_bwd), std::get<1>(prep_bwd), std::get<2>(prep_bwd),
                dg_raw, dbeta_raw, grad_state};
    }
};

struct GdnPackedAutograd : public torch::autograd::Function<GdnPackedAutograd> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& q,
        const torch::Tensor& k,
        const torch::Tensor& v,
        const torch::Tensor& g,
        const torch::Tensor& beta,
        const torch::Tensor& cu_seqlens,
        const torch::Tensor& initial_state) {
        at::AutoDispatchBelowADInplaceOrView guard;
        const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
        validate_packed(q, k, v, g, beta, cu_seqlens, initial_state);
        Packed pk = make_packed(cu_seqlens, q.size(1), q);
        auto result = chunk_forward_all(q, k, v, g, beta, initial_state, &pk);
        ctx->save_for_backward(
            {q, k, v, g, beta, cu_seqlens, initial_state, result.aw, result.au});
        ctx->saved_data["has_initial_state"] =
            initial_state.defined() && initial_state.numel() > 0;
        auto dummy = torch::empty({0}, q.options());
        return {result.o, result.final_state, dummy, dummy, dummy};
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        at::AutoDispatchBelowADInplaceOrView guard;
        auto saved = ctx->get_saved_variables();
        const torch::Tensor& q = saved[0];
        const torch::Tensor& k = saved[1];
        const torch::Tensor& v = saved[2];
        const torch::Tensor& g = saved[3];
        const torch::Tensor& beta = saved[4];
        const torch::Tensor& cu_seqlens = saved[5];
        const torch::Tensor& initial_state = saved[6];
        const torch::Tensor& aw = saved[7];
        const torch::Tensor& au = saved[8];
        const bool has_initial_state = ctx->saved_data["has_initial_state"].toBool();
        const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
        Packed pk = make_packed(cu_seqlens, q.size(1), q);
        const torch::Tensor do_tm = grad_outputs[0].contiguous();
        torch::Tensor dht;
        if (grad_outputs.size() > 1 && grad_outputs[1].defined() &&
            grad_outputs[1].numel() > 0) {
            dht = grad_outputs[1].contiguous();
        }
        auto prep = packed_prep_host(q, k, v, g, beta, pk);
        const torch::Tensor& qh = std::get<0>(prep);
        const torch::Tensor& kh = std::get<1>(prep);
        const torch::Tensor& vh = std::get<2>(prep);
        const torch::Tensor& gh = std::get<3>(prep);
        const torch::Tensor& bh = std::get<4>(prep);
        auto factors = factors_fwd_host(kh, vh, bh, aw, au, &pk);
        const torch::Tensor& w = std::get<0>(factors);
        const torch::Tensor& u = std::get<1>(factors);
        auto rec = recurrence_fwd_host(
            kh, w, u, gh, has_initial_state ? initial_state : torch::Tensor(), false, &pk);
        const torch::Tensor& h = std::get<0>(rec);
        const torch::Tensor& v_new = std::get<1>(rec);

        auto dv_local = bwd_dv_local_host(qh, kh, gh, do_tm, &pk);
        auto dhu = bwd_dhu_host(qh, kh, w, gh, dht, do_tm, dv_local, has_initial_state, &pk);
        const torch::Tensor& dh = std::get<0>(dhu);
        const torch::Tensor& dh0 = std::get<1>(dhu);
        const torch::Tensor& dv_new = std::get<2>(dhu);
        auto qkwg = bwd_dqkwg_host(qh, kh, v_new, w, gh, h, dh, do_tm, dv_new, &pk);
        const torch::Tensor& dq = std::get<0>(qkwg);
        const torch::Tensor& dk1 = std::get<1>(qkwg);
        const torch::Tensor& dw = std::get<2>(qkwg);
        auto wy_bwd = wy_bwd_host(kh, vh, bh, gh, aw, au, dw, dv_new, &pk);
        const torch::Tensor& dk2 = std::get<0>(wy_bwd);
        const torch::Tensor& dv_orig = std::get<1>(wy_bwd);
        const torch::Tensor& dbeta = std::get<2>(wy_bwd);
        const torch::Tensor& dg2 = std::get<3>(wy_bwd);
        torch::Tensor dg_part = std::get<3>(qkwg);
        dg_part.index({0}).add_(dg2);
        auto gates = bwd_gates_host(dg_part, dbeta, &pk);
        const torch::Tensor& dg_raw = std::get<0>(gates);
        const torch::Tensor& dbeta_raw = std::get<1>(gates);
        auto dk_total = dk1.add(dk2);
        auto prep_bwd = bwd_prep_host(q, k, v, dq, dk_total, dv_orig, &pk);
        torch::Tensor grad_state;
        if (has_initial_state && ctx->needs_input_grad(6)) grad_state = dh0;
        return {std::get<0>(prep_bwd), std::get<1>(prep_bwd), std::get<2>(prep_bwd),
                dg_raw, dbeta_raw, torch::Tensor(), grad_state};
    }
};

} // namespace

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
                        const c10::optional<torch::Tensor>& cu_seqlens) {
    if (mode == 0) return gated_deltanet_fwd_prep(q, k, v, g, beta, eps, chunk);
    if (mode == 1) {
        torch::Tensor state =
            initial_state.has_value() ? *initial_state : torch::Tensor();
        if (!state.defined())
            state = torch::empty({0}, q.options().dtype(torch::kFloat32));
        const at::cuda::OptionalCUDAGuard guard(device_of(q));
        if (cu_seqlens.has_value()) {
            torch::Tensor cu = normalize_cu_seqlens(cu_seqlens, q);
            validate_packed(q, k, v, g, beta, cu, state);
            Packed pk = make_packed(cu, q.size(1), q);
            auto result = chunk_forward_all(q, k, v, g, beta, state, &pk);
            auto dummy = torch::empty({0}, q.options());
            return {result.o, result.final_state, dummy, dummy, dummy};
        }
        validate_chunk(q, k, v, g, beta, state);
        auto result = chunk_forward_all(q, k, v, g, beta, state);
        auto dummy = torch::empty({0}, q.options());
        return {result.o, result.final_state, dummy, dummy, dummy};
    }
    if (mode == 2) {
        TORCH_CHECK(initial_state.has_value(), "step mode requires a recurrent state");
        auto [out, next_state] = gated_deltanet_step(q, k, v, g, beta, *initial_state, scale);
        auto dummy = torch::empty({0}, q.options());
        return {out, next_state, dummy, dummy, dummy};
    }
    TORCH_CHECK(false, "unknown gated_deltanet_fwd mode ", mode);
}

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
                            const c10::optional<torch::Tensor>& cu_seqlens) {
    if (mode == 1 && at::GradMode::is_enabled()) {
        torch::Tensor state =
            initial_state.has_value() ? *initial_state : torch::Tensor();
        if (!state.defined())
            state = torch::empty({0}, q.options().dtype(torch::kFloat32));
        if (any_requires_grad(q, k, v, g, beta, state)) {
            if (cu_seqlens.has_value()) {
                torch::Tensor cu = normalize_cu_seqlens(cu_seqlens, q);
                auto out = GdnPackedAutograd::apply(q, k, v, g, beta, cu, state);
                return {out[0], out[1], out[2], out[3], out[4]};
            }
            auto out = GdnFwdAutograd::apply(q, k, v, g, beta, state);
            return {out[0], out[1], out[2], out[3], out[4]};
        }
    }
    return gated_deltanet_fwd_cuda(q, k, v, g, beta, eps, chunk, initial_state,
                                   output_final_state, scale, mode, cu_seqlens);
}

} // namespace astrai::gdn
