"""Multi-head Latent Attention (MLA) layer."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from astrai.config.model_config import TransformerConfig
from astrai.extension.attention import flash_mla_with_kvcache, mla_attention
from astrai.extension.rotary import apply_rotary_emb
from astrai.model.components.attention.common import (
    AttnFactory,
    BaseAttention,
    scaled_dot_product_attention,
)
from astrai.model.components.linear import Linear
from astrai.model.components.norm import RMSNorm
from astrai.model.kv_cache import (
    DecodeKVCache,
    KVCache,
    LatentLayerHandle,
    PrefillKVCache,
)


def split_kv_b_projection(
    weight: Tensor,
    n_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    *,
    contiguous: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Split ``kv_b_proj.weight`` into ``(w_uk [H, nope, lora], w_uv [H, v, lora])``."""
    per_head = qk_nope_head_dim + v_head_dim
    if weight.ndim != 2 or weight.size(0) != n_heads * per_head:
        raise ValueError(
            f"kv_b_proj weight must have shape [{n_heads * per_head}, lora], "
            f"got {tuple(weight.shape)}"
        )
    grouped = weight.reshape(n_heads, per_head, weight.size(1))
    w_uk, w_uv = grouped[:, :qk_nope_head_dim], grouped[:, qk_nope_head_dim:]
    return (w_uk.contiguous(), w_uv.contiguous()) if contiguous else (w_uk, w_uv)


def _slice_prefill_mask(
    attn_mask: Tensor, batch_idx: int, q_len: int, kv_len: int
) -> Tensor:
    """Slice and normalize a 2D/3D/4D attention mask for one cached-prefill sequence."""
    if attn_mask.ndim == 2:
        mask = attn_mask[:, None, None, :]
    elif attn_mask.ndim == 3:
        mask = attn_mask[:, None, :, :]
    elif attn_mask.ndim == 4:
        mask = attn_mask
    else:
        raise ValueError("attention mask must be 2D, 3D or 4D")
    item = mask[:1] if mask.size(0) == 1 else mask[batch_idx : batch_idx + 1]
    missing = False if item.dtype == torch.bool else float("-inf")
    rows = item.size(-2)
    item = item[..., :q_len, :kv_len]
    if rows != 1 and item.size(-2) < q_len:
        item = F.pad(item, (0, 0, 0, q_len - item.size(-2)), value=missing)
    if item.size(-1) < kv_len:
        item = F.pad(item, (0, kv_len - item.size(-1)), value=missing)
    return item


@AttnFactory.register("mla")
class MLA(BaseAttention):
    """Multi-head Latent Attention with optional low-rank query compression.

    ``forward`` and ``prefill`` run the materialized multi-head form, while
    ``decode_step`` runs the absorbed single-head latent form using ``W_UK`` on
    the query and ``W_UV`` on the attention output before ``o_proj``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        norm_eps: float = 1e-6,
        use_qk_norm: bool = False,
        use_gated_attention: bool = False,
        layer_id: int = 0,
        n_layers: int = 1,
        v_head_dim: Optional[int] = None,
        q_lora_rank: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        for name, value in (
            ("n_heads", n_heads),
            ("kv_lora_rank", kv_lora_rank),
            ("qk_nope_head_dim", qk_nope_head_dim),
            ("qk_rope_head_dim", qk_rope_head_dim),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"MLA requires a positive {name}, got {value!r}")
        if qk_rope_head_dim % 2:
            raise ValueError("qk_rope_head_dim must be even for RoPE")

        self.dim = dim
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim or self.head_dim
        if self.v_head_dim < 1:
            raise ValueError("MLA v_head_dim must be positive")
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.use_qk_norm = use_qk_norm
        self.use_gated_attention = use_gated_attention

        self.q_proj = None
        self.q_a_proj = None
        self.q_a_norm = None
        self.q_b_proj = None

        if q_lora_rank is not None:
            self.q_a_proj = Linear(dim, q_lora_rank)
            self.q_a_norm = RMSNorm(q_lora_rank, norm_eps)
            self.q_b_proj = Linear(q_lora_rank, n_heads * self.head_dim)
        else:
            self.q_proj = Linear(dim, n_heads * self.head_dim)

        self.kv_a_proj = Linear(dim, kv_lora_rank + qk_rope_head_dim)
        self.kv_norm = RMSNorm(kv_lora_rank, norm_eps)
        self.kv_b_proj = Linear(
            kv_lora_rank, n_heads * (qk_nope_head_dim + self.v_head_dim)
        )
        self.o_proj = Linear(
            n_heads * self.v_head_dim, dim, init_std=0.02 / (2 * n_layers) ** 0.5
        )

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, norm_eps)
            self.k_norm = RMSNorm(self.head_dim, norm_eps)
        if self.use_gated_attention:
            self.gate = Linear(dim, n_heads * self.v_head_dim)

    @classmethod
    def rotary_dim(cls, config: TransformerConfig) -> Optional[int]:
        return config.attention.mla.qk_rope_head_dim

    @classmethod
    def from_config(cls, config: TransformerConfig, layer_id: int) -> "MLA":
        attention = config.attention
        mla = attention.mla
        return cls(
            dim=config.hidden_size,
            n_heads=attention.num_heads,
            kv_lora_rank=mla.kv_lora_rank,
            qk_nope_head_dim=mla.qk_nope_head_dim,
            qk_rope_head_dim=mla.qk_rope_head_dim,
            norm_eps=config.rms_norm_eps,
            use_qk_norm=attention.qk_norm,
            use_gated_attention=attention.output_gate,
            layer_id=layer_id,
            n_layers=config.num_hidden_layers,
            v_head_dim=mla.v_head_dim,
            q_lora_rank=mla.q_lora_rank,
        )

    def _query(self, x: Tensor) -> Tensor:
        proj = (
            self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
            if self.q_a_proj is not None
            else self.q_proj(x)
        )
        return proj.reshape(*x.shape[:-1], self.n_heads, self.head_dim)

    def _compress(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        c_kv, k_rope = torch.split(
            self.kv_a_proj(x), (self.kv_lora_rank, self.qk_rope_head_dim), dim=-1
        )
        return self.kv_norm(c_kv), k_rope

    def _rotate_shared_key(self, k_rope: Tensor, rotary_emb: Tensor) -> Tensor:
        return apply_rotary_emb(k_rope[..., None, :], rotary_emb).squeeze(-2)

    def _gated(self, out: Tensor, x: Tensor) -> Tensor:
        return out * F.sigmoid(self.gate(x)) if self.use_gated_attention else out

    def _expand_kv(self, c_kv: Tensor, k_rope_rot: Tensor) -> Tuple[Tensor, Tensor]:
        expanded = self.kv_b_proj(c_kv).reshape(
            *c_kv.shape[:-1],
            self.n_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        k_nope, v = torch.split(
            expanded, (self.qk_nope_head_dim, self.v_head_dim), dim=-1
        )
        k = torch.cat(
            (k_nope, k_rope_rot[..., None, :].expand(*k_nope.shape[:-1], -1)), dim=-1
        )
        return k, v

    def _project_output(self, out: Tensor, x: Tensor) -> Tensor:
        return self.o_proj(
            self._gated(out.reshape(*x.shape[:-1], self.n_heads * self.v_head_dim), x)
        )

    def _split_kv_b_views(self) -> Tuple[Tensor, Tensor]:
        """Return zero-copy strided views ``(w_uk [H, nope, lora], w_uv [H, v, lora])``."""
        return split_kv_b_projection(
            self.kv_b_proj.weight.detach(),
            self.n_heads,
            self.qk_nope_head_dim,
            self.v_head_dim,
            contiguous=False,
        )

    def _absorb_step(
        self,
        q_nope: Tensor,
        w_uk: Tensor,
        q_rope: Tensor,
        k_rope: Tensor,
        c_kv: Tensor,
        cos_sin: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        if (
            q_nope.dtype in (torch.bfloat16, torch.float16)
            and w_uk.dtype == q_nope.dtype
        ):
            absorbed = torch.bmm(q_nope.transpose(0, 1), w_uk).transpose(0, 1)
        else:
            absorbed = torch.einsum("bhd,hdk->bhk", q_nope.float(), w_uk.float()).to(
                q_nope.dtype
            )
        table = cos_sin.unsqueeze(1)
        rotated_q = apply_rotary_emb(q_rope.unsqueeze(1), table).squeeze(1)
        rotated_k = (
            apply_rotary_emb(k_rope[:, None, None, :], table).squeeze(1).squeeze(-2)
        )
        q_absorbed = torch.cat((absorbed, rotated_q), dim=-1)
        latent = torch.cat((c_kv, rotated_k), dim=-1).view(c_kv.size(0), 1, 1, -1)
        return q_absorbed, latent

    def _project_absorbed_values(self, out: Tensor, w_uv: Tensor) -> Tensor:
        if out.dtype in (torch.bfloat16, torch.float16) and w_uv.dtype == out.dtype:
            bs = out.shape[0] * out.shape[1]
            out_h = out.reshape(bs, self.n_heads, self.kv_lora_rank).transpose(0, 1)
            values = torch.bmm(out_h, w_uv.transpose(1, 2)).transpose(0, 1)
            return values.reshape(
                out.shape[0], out.shape[1], self.n_heads, self.v_head_dim
            )
        return torch.einsum("bshk,hvk->bshv", out.float(), w_uv.float()).to(out.dtype)

    def _attend_absorbed(
        self,
        x3: Tensor,
        q_absorbed: Tensor,
        lat_hist: Tensor,
        w_uv: Tensor,
        mask: Optional[Tensor],
    ) -> Tensor:
        out = mla_attention(
            q_absorbed.unsqueeze(1),
            lat_hist,
            lat_hist[..., : self.kv_lora_rank],
            scale=self.head_dim**-0.5,
            mask=mask,
        )
        values = self._project_absorbed_values(out, w_uv)
        return self._project_output(values, x3)

    def _materialize(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = False,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        q_nope, q_rope = torch.split(
            self._query(x), (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x)
        q_rope = apply_rotary_emb(q_rope, rotary_emb)
        k_rope_rot = self._rotate_shared_key(k_rope, rotary_emb)
        k, v = self._expand_kv(c_kv, k_rope_rot)
        q = torch.cat((q_nope, q_rope), dim=-1)
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if kv_cache is not None:
            out = scaled_dot_product_attention(
                q,
                k,
                v,
                kv_cache=kv_cache,
                layer_id=self.layer_id,
                mask=attn_mask,
                is_causal=is_causal,
                cu_seqlens=cu_seqlens,
            )
        else:
            out = mla_attention(
                q,
                k,
                v,
                is_causal=is_causal,
                scale=self.head_dim**-0.5,
                mask=attn_mask,
                cu_seqlens=None if cu_seqlens is None else cu_seqlens.tolist(),
            )
        latent = torch.cat((c_kv, k_rope_rot), dim=-1).unsqueeze(-2)
        return self._project_output(out, x), latent

    def _forward_prefill_cache(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        kv_cache: PrefillKVCache,
        attn_mask: Optional[Tensor],
        is_causal: bool,
        cu_seqlens: Optional[Tensor],
    ) -> Tensor:
        offsets_q = cu_seqlens if cu_seqlens is not None else kv_cache.cu_seqlens_q
        packed_uniform = offsets_q is None and x.ndim == 2
        if packed_uniform:
            batch = kv_cache.page_table.size(0)
            seq_len = x.shape[0] // batch
            x = x.reshape(batch, seq_len, x.shape[-1])
            rotary_emb = rotary_emb.reshape(batch, seq_len, *rotary_emb.shape[1:])

        q_nope, q_rope = torch.split(
            self._query(x), (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x)
        q_rope = apply_rotary_emb(q_rope, rotary_emb)
        k_rope_rot = self._rotate_shared_key(k_rope, rotary_emb)
        latent = torch.cat((c_kv, k_rope_rot), dim=-1).unsqueeze(-2)

        storage = kv_cache.layer(self.layer_id).storage
        past = kv_cache.cache_seqlens
        storage.write_prefill(
            self.layer_id, kv_cache.page_table, past, latent, offsets_q
        )

        q = torch.cat((q_nope, q_rope), dim=-1)
        if int(past.max().item()) == 0:
            k, v = self._expand_kv(c_kv, k_rope_rot)
            if self.use_qk_norm:
                q, k = self.q_norm(q), self.k_norm(k)
            unbatched = offsets_q is not None and q.ndim == 3
            if unbatched:
                q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            out = mla_attention(
                q,
                k,
                v,
                is_causal=is_causal,
                scale=self.head_dim**-0.5,
                mask=attn_mask,
                cu_seqlens=None if offsets_q is None else offsets_q.tolist(),
            )
            if unbatched:
                out = out.squeeze(0)
        else:
            pieces = []
            bounds = None if offsets_q is None else offsets_q.tolist()
            n_seq = x.shape[0] if bounds is None else len(bounds) - 1
            for b in range(n_seq):
                if bounds is None:
                    q_b = q[b : b + 1]
                    seq_len_b = x.shape[1]
                else:
                    start, end = bounds[b], bounds[b + 1]
                    q_b = q[start:end].unsqueeze(0)
                    seq_len_b = end - start
                total_len = int(past[b].item()) + seq_len_b
                lat_b = storage.gather_seq(
                    self.layer_id, kv_cache.page_table[b], total_len
                )
                k_b, v_b = self._expand_kv(
                    lat_b[..., 0, : self.kv_lora_rank],
                    lat_b[..., 0, self.kv_lora_rank :],
                )
                if self.use_qk_norm:
                    q_b, k_b = self.q_norm(q_b), self.k_norm(k_b)
                mask_b = (
                    _slice_prefill_mask(attn_mask, b, seq_len_b, total_len)
                    if attn_mask is not None
                    else None
                )
                out_b = mla_attention(
                    q_b,
                    k_b,
                    v_b,
                    is_causal=is_causal,
                    scale=self.head_dim**-0.5,
                    mask=mask_b,
                )
                pieces.append(out_b if bounds is None else out_b.squeeze(0))
            out = torch.cat(pieces, dim=0)

        res = self._project_output(out, x)
        return res.reshape(-1, res.shape[-1]) if packed_uniform else res

    def _forward_decode_cache(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        kv_cache: DecodeKVCache,
        attn_mask: Optional[Tensor],
    ) -> Tensor:
        squeezed = x.ndim == 2
        x3 = x.unsqueeze(1) if squeezed else x
        rot3 = rotary_emb.unsqueeze(1) if rotary_emb.ndim == 3 else rotary_emb
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()

        q_nope, q_rope = torch.split(
            self._query(x3), (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x3)

        if not self.use_qk_norm:
            w_uk, w_uv = self._split_kv_b_views()
            q_absorbed, latent = self._absorb_step(
                q_nope[:, 0],
                w_uk,
                q_rope[:, 0],
                k_rope[:, 0],
                c_kv[:, 0],
                rot3[:, 0],
            )
            if attn_mask is None:
                attn_out, _ = flash_mla_with_kvcache(
                    q_absorbed.unsqueeze(1),
                    kv_cache.layer(self.layer_id).buffer,
                    kv_cache.page_table,
                    kv_cache.cache_seqlens,
                    head_dim_v=self.kv_lora_rank,
                    softmax_scale=self.head_dim**-0.5,
                    causal=True,
                    new_latent=latent[:, 0, 0],
                    o_part=kv_cache.o_part,
                    ml_part=kv_cache.ml_part,
                )
                values = self._project_absorbed_values(attn_out, w_uv)
                out = self._project_output(values, x3)
            else:
                lat_hist, mask = kv_cache.layer(
                    self.layer_id
                ).storage.write_decode_and_gather(
                    self.layer_id,
                    kv_cache.page_table,
                    kv_cache.cache_seqlens,
                    latent[:, 0],
                    capturing=capturing,
                    attn_mask=attn_mask,
                )
                out = self._attend_absorbed(x3, q_absorbed, lat_hist, w_uv, mask)
        else:
            q_rope = apply_rotary_emb(q_rope, rot3)
            k_rope_rot = self._rotate_shared_key(k_rope, rot3)
            latent_tok = torch.cat((c_kv, k_rope_rot), dim=-1).unsqueeze(-2)[:, 0]
            lat_hist, mask = kv_cache.layer(
                self.layer_id
            ).storage.write_decode_and_gather(
                self.layer_id,
                kv_cache.page_table,
                kv_cache.cache_seqlens,
                latent_tok,
                capturing=capturing,
                attn_mask=attn_mask,
            )
            k_hist, v_hist = self._expand_kv(
                lat_hist[..., 0, : self.kv_lora_rank],
                lat_hist[..., 0, self.kv_lora_rank :],
            )
            q = self.q_norm(torch.cat((q_nope, q_rope), dim=-1))
            k_hist = self.k_norm(k_hist)
            attn_out = mla_attention(
                q,
                k_hist,
                v_hist,
                scale=self.head_dim**-0.5,
                mask=mask,
            )
            out = self._project_output(attn_out, x3)
        return out.squeeze(1) if squeezed else out

    def forward(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        is_causal: bool = False,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        if isinstance(kv_cache, (PrefillKVCache, DecodeKVCache)) and isinstance(
            kv_cache.layer(self.layer_id), LatentLayerHandle
        ):
            if isinstance(kv_cache, DecodeKVCache):
                return self._forward_decode_cache(x, rotary_emb, kv_cache, attn_mask)
            if isinstance(kv_cache, PrefillKVCache):
                return self._forward_prefill_cache(
                    x, rotary_emb, kv_cache, attn_mask, is_causal, cu_seqlens
                )
        if kv_cache is not None and self.v_head_dim != self.head_dim:
            raise NotImplementedError(
                "MLA paged latent cache requires LatentStorage on KVCache; "
                "provide a LatentLayerHandle or call prefill()/decode_step()"
            )
        out, _ = self._materialize(
            x, rotary_emb, attn_mask, kv_cache, is_causal, cu_seqlens
        )
        return out

    def prefill(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Prompt pass returning ``(output, latent [B, S, 1, lora + rope])``."""
        if x.ndim != 3:
            raise ValueError("MLA prefill expects [batch, seq, hidden]")
        return self._materialize(x, rotary_emb, attn_mask, None, is_causal=True)

    def decode_step(
        self,
        x: Tensor,
        rotary_emb: Tensor,
        past_latent: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Single-token absorbed decode against a single-head latent history."""
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("MLA decode_step expects exactly one token per sequence")
        if self.use_qk_norm:
            raise NotImplementedError(
                "MLA absorbed decode_step does not support use_qk_norm"
            )
        w_uk, w_uv = self._split_kv_b_views()
        q_nope, q_rope = torch.split(
            self._query(x), (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        c_kv, k_rope = self._compress(x)
        q_absorbed, latent = self._absorb_step(
            q_nope[:, 0],
            w_uk,
            q_rope[:, 0],
            k_rope[:, 0],
            c_kv[:, 0],
            rotary_emb[:, 0],
        )
        if past_latent is not None:
            if past_latent.size(-1) != latent.size(-1):
                raise ValueError(
                    f"latent history width {past_latent.size(-1)} does not match "
                    f"this layer's {latent.size(-1)}"
                )
            latent = torch.cat((past_latent.to(latent.dtype), latent), dim=1)
        out = self._attend_absorbed(x, q_absorbed, latent, w_uv, attn_mask)
        return out, latent
