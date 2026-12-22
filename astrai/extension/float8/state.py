"""Module-owned FP8 scaling state and stateless-primitive autograd dispatch."""

import weakref
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_ORIG_F_LINEAR = F.linear

from astrai.extension.float8.quantize import quantize, quantize_scaled
from astrai.extension.gemm.binding import gemm

_RING_EXTRA = 38  # RingLayout{hist_len}.size(2) == hist_len + 4 + 32 + 2

_QUANT_MAX = {
    torch.float8_e4m3fn: 448.0,
    torch.float8_e5m2: 57344.0,
}


def _quant_max(dtype: torch.dtype) -> float:
    return _QUANT_MAX[dtype]


def _up16(v: int) -> int:
    return (v + 15) // 16 * 16


def _pad2(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad a 2D tensor to the FP8 GEMM 16-element alignment."""
    pr, pc = rows - t.shape[0], cols - t.shape[1]
    return t if pr == 0 and pc == 0 else F.pad(t, (0, pc, 0, pr))


class ScaleRing:
    """Per-operand FP8 scaling state backed by a CUDA RingLayout buffer."""

    def __init__(
        self,
        history_len: int = 16,
        margin: int = 0,
        quant_max: float = 448.0,
        dynamic: bool = False,
    ):
        self.history_len = history_len
        self.margin = margin
        self.quant_max = quant_max
        self.dynamic = dynamic
        self.hist_idx = 0
        self.parity = 0
        self.seeded = False
        self.buf: Optional[torch.Tensor] = None

    def _ensure_buf(self, device: torch.device) -> None:
        if self.buf is not None and self.buf.device == device:
            return
        buf = torch.zeros(
            self.history_len + _RING_EXTRA, dtype=torch.float32, device=device
        )
        buf[self.history_len] = 1.0
        buf[self.history_len + 1] = 1.0
        buf[self.history_len + 36] = 1.0
        buf[self.history_len + 37] = 1.0
        self.buf = buf

    def _scale_offset(self, p: int) -> int:
        return self.history_len if p == 0 else self.history_len + 36

    def _recip_offset(self, p: int) -> int:
        return self.history_len + 1 if p == 0 else self.history_len + 37

    def scale_view(self, p: Optional[int] = None) -> torch.Tensor:
        idx = self.parity if p is None else p
        return self.buf[self._scale_offset(idx)]

    def inv_scale_view(self, p: Optional[int] = None) -> torch.Tensor:
        idx = self.parity if p is None else p
        return self.buf[self._recip_offset(idx)]

    def quantize_tensor(
        self,
        x: torch.Tensor,
        *,
        dtype: torch.dtype,
        tdtype: Optional[torch.dtype] = None,
        advance: bool = True,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        if self.dynamic:
            scale = self._scale_of(x)
            inv_scale = torch.reciprocal(scale)
            q, qt, _ = quantize(x, inv_scale, dtype=dtype, tdtype=tdtype)
            return q, qt, scale

        self._ensure_buf(x.device)
        if not self.seeded:
            self._seed(x)
        # Clone: the ring slot is rewritten two steps later, while backward
        # may still need this step's scale.
        cur_scale = self.scale_view(self.parity).clone()
        cur_inv = self.inv_scale_view(self.parity)
        if not advance:
            q, qt, _ = quantize(x, cur_inv, dtype=dtype, tdtype=tdtype)
            return q, qt, cur_scale

        nxt_p = self.parity ^ 1
        q, qt, _ = quantize_scaled(
            x,
            cur_inv,
            self.buf,
            hist_len=self.history_len,
            hist_idx=self.hist_idx,
            dtype=dtype,
            tdtype=tdtype,
            margin=self.margin,
            quant_max=self.quant_max,
            next_scale=self.scale_view(nxt_p),
            next_inv_scale=self.inv_scale_view(nxt_p),
        )
        self.hist_idx = (self.hist_idx + 1) % self.history_len
        self.parity = nxt_p
        return q, qt, cur_scale

    def _scale_of(self, x: torch.Tensor) -> torch.Tensor:
        amax = x.abs().amax().float().clamp_min(1e-12)
        return amax / self.quant_max / (2.0**self.margin)

    def _seed(self, x: torch.Tensor) -> None:
        """First use: publish the current amax scale to both parity slots."""
        scale = self._scale_of(x)
        recip = torch.reciprocal(scale)
        for p in (0, 1):
            self.buf[self._scale_offset(p)] = scale
            self.buf[self._recip_offset(p)] = recip
        self.seeded = True

    def reset(self) -> None:
        self.hist_idx = 0
        self.parity = 0
        self.seeded = False
        self.buf = None

    def state_dict(self) -> Optional[Dict]:
        if self.buf is None:
            return None
        return {
            "buf": self.buf.detach().cpu(),
            "history_len": self.history_len,
            "margin": self.margin,
            "quant_max": self.quant_max,
            "dynamic": self.dynamic,
            "hist_idx": self.hist_idx,
            "parity": self.parity,
        }

    def load_state_dict(self, sd: Optional[Dict]) -> None:
        if sd is None:
            self.reset()
            return
        self.history_len = int(sd["history_len"])
        self.margin = int(sd["margin"])
        self.quant_max = float(sd["quant_max"])
        self.dynamic = bool(sd["dynamic"])
        self.hist_idx = int(sd["hist_idx"])
        self.parity = int(sd["parity"])
        self.seeded = True
        buf = sd["buf"]
        device = self.buf.device if self.buf is not None else torch.device("cuda")
        self.buf = buf.to(device=device, dtype=torch.float32)


class WeightCast:
    """Version- and storage-checked FP8 weight cache owned by a single Linear module."""

    def __init__(self) -> None:
        self.w_q: Optional[torch.Tensor] = None
        self.w_qt: Optional[torch.Tensor] = None
        self.w_scale: Optional[torch.Tensor] = None
        self.version: int = -1
        self.data_ptr: int = 0
        self.device: Optional[torch.device] = None
        self.src_shape: Optional[Tuple[int, ...]] = None
        self.src_stride: Optional[Tuple[int, ...]] = None
        self.fmt_fwd: Optional[torch.dtype] = None
        self.fmt_bwd: Optional[torch.dtype] = None
        self.src_dtype: Optional[torch.dtype] = None

    def clear(self) -> None:
        self.w_q = None
        self.w_qt = None
        self.w_scale = None
        self.version = -1
        self.data_ptr = 0
        self.device = None
        self.src_shape = None
        self.src_stride = None
        self.fmt_fwd = None
        self.fmt_bwd = None
        self.src_dtype = None

    def get(
        self,
        weight: torch.Tensor,
        ring: ScaleRing,
        fmt_fwd: torch.dtype,
        fmt_bwd: Optional[torch.dtype],
        *,
        advance: bool,
        shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        ver = weight._version
        ptr = weight.data_ptr()
        dev = weight.device
        w_shape = tuple(weight.shape)
        w_stride = tuple(weight.stride())
        need_bwd = fmt_bwd is not None
        hit = (
            self.w_q is not None
            and self.version == ver
            and self.data_ptr == ptr
            and self.device == dev
            and self.src_shape == w_shape
            and self.src_stride == w_stride
            and self.fmt_fwd == fmt_fwd
            and self.src_dtype == weight.dtype
            and (shape is None or tuple(self.w_q.shape) == tuple(shape))
            and (not need_bwd or (self.w_qt is not None and self.fmt_bwd == fmt_bwd))
        )
        if hit:
            return self.w_q, self.w_qt, self.w_scale

        src = weight.contiguous()
        if shape is not None:
            src = _pad2(src, *shape)
        w_q, w_qt, w_scale = ring.quantize_tensor(
            src, dtype=fmt_fwd, tdtype=fmt_bwd, advance=advance
        )
        self.w_q = w_q
        self.w_qt = w_qt
        self.w_scale = w_scale
        self.version = ver
        self.data_ptr = ptr
        self.device = dev
        self.src_shape = w_shape
        self.src_stride = w_stride
        self.fmt_fwd = fmt_fwd
        self.fmt_bwd = fmt_bwd
        self.src_dtype = weight.dtype
        return w_q, w_qt, w_scale


_STATE_REFS: List[weakref.ref] = []
_TENSOR_STATES: Dict[int, "FP8LinearState"] = {}


def _register_state(state: "FP8LinearState") -> None:
    _STATE_REFS[:] = [r for r in _STATE_REFS if r() is not None]
    _STATE_REFS.append(weakref.ref(state))


def live_states() -> List["FP8LinearState"]:
    out: List[FP8LinearState] = []
    kept: List[weakref.ref] = []
    for r in _STATE_REFS:
        s = r()
        if s is not None:
            kept.append(r)
            out.append(s)
    _STATE_REFS[:] = kept
    return out


class FP8LinearState:
    """Per-layer FP8 state (3 ScaleRings + WeightCast) owned by Linear."""

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name
        self.recipe_sig: Optional[Tuple] = None
        self.x_ring: Optional[ScaleRing] = None
        self.w_ring: Optional[ScaleRing] = None
        self.g_ring: Optional[ScaleRing] = None
        self.w_cache = WeightCast()
        _register_state(self)

    def ensure_recipe(
        self,
        history_len: int,
        margin: int,
        dynamic: bool,
        fp8_format: Tuple[torch.dtype, torch.dtype],
    ) -> None:
        sig = (history_len, margin, dynamic, fp8_format)
        if sig == self.recipe_sig and self.x_ring is not None:
            return
        fmt_fwd, fmt_bwd = fp8_format
        self.x_ring = ScaleRing(
            history_len, margin, _quant_max(fmt_fwd), dynamic=dynamic
        )
        self.w_ring = ScaleRing(
            history_len, margin, _quant_max(fmt_fwd), dynamic=dynamic
        )
        self.g_ring = ScaleRing(
            history_len, margin, _quant_max(fmt_bwd), dynamic=dynamic
        )
        self.w_cache.clear()
        self.recipe_sig = sig

    def reset(self) -> None:
        if self.x_ring is not None:
            self.x_ring.reset()
        if self.w_ring is not None:
            self.w_ring.reset()
        if self.g_ring is not None:
            self.g_ring.reset()
        self.w_cache.clear()

    def state_dict(self) -> Optional[Dict]:
        if self.x_ring is None:
            return None
        x_sd = self.x_ring.state_dict()
        w_sd = self.w_ring.state_dict()
        g_sd = self.g_ring.state_dict()
        if x_sd is None and w_sd is None and g_sd is None:
            return None
        return {
            "recipe_sig": (
                self.recipe_sig[0],
                self.recipe_sig[1],
                self.recipe_sig[2],
                str(self.recipe_sig[3][0]),
                str(self.recipe_sig[3][1]),
            ),
            "x_ring": x_sd,
            "w_ring": w_sd,
            "g_ring": g_sd,
        }

    def load_state_dict(self, sd: Dict) -> None:
        if self.x_ring is None:
            hist_len, margin, dynamic, f0, f1 = sd["recipe_sig"]
            dmap = {
                "torch.float8_e4m3fn": torch.float8_e4m3fn,
                "torch.float8_e5m2": torch.float8_e5m2,
            }
            self.ensure_recipe(
                int(hist_len), int(margin), bool(dynamic), (dmap[f0], dmap[f1])
            )
        self.x_ring.load_state_dict(sd["x_ring"])
        self.w_ring.load_state_dict(sd["w_ring"])
        self.g_ring.load_state_dict(sd["g_ring"])
        self.w_cache.clear()


def state_for_weight(weight: torch.Tensor) -> FP8LinearState:
    key = id(weight)
    st = _TENSOR_STATES.get(key)
    if st is None:
        st = FP8LinearState()
        _TENSOR_STATES[key] = st
        weakref.finalize(weight, _TENSOR_STATES.pop, key, None)
    return st


def _can_use_fp8(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> bool:
    if not (x.is_cuda and weight.is_cuda):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        return False
    if bias is not None and (not bias.is_cuda or bias.dtype != x.dtype):
        return False
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        return False
    return x.numel() > 0 and weight.numel() > 0


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, state, recipe, fp8_format, is_train, need_bwd):
        k = x.shape[-1]
        n = weight.shape[0]
        x_2d = x.reshape(-1, k).contiguous()
        m = x_2d.shape[0]
        mp, np_, kp = _up16(m), _up16(n), _up16(k)
        x_2d = _pad2(x_2d, mp, kp)
        fmt_fwd, fmt_bwd = fp8_format
        state.ensure_recipe(
            recipe.history_len, recipe.margin, recipe.dynamic, fp8_format
        )

        advance = bool(is_train)
        need_bwd = bool(need_bwd) and any(ctx.needs_input_grad[:3])
        x_q, x_qt, x_scale = state.x_ring.quantize_tensor(
            x_2d,
            dtype=fmt_fwd,
            tdtype=fmt_bwd if need_bwd else None,
            advance=advance,
        )
        w_q, w_qt, w_scale = state.w_cache.get(
            weight,
            state.w_ring,
            fmt_fwd,
            fmt_bwd if need_bwd else None,
            advance=advance,
            shape=(np_, kp),
        )
        if bias is not None and np_ != n:
            bias = F.pad(bias, (0, np_ - n))
        out_2d = gemm(
            x_q,
            w_q,
            a_scale=x_scale,
            b_scale=w_scale,
            trans_a=False,
            trans_b=True,
            bias=bias,
        )
        if need_bwd:
            ctx.save_for_backward(x_qt, x_scale, w_qt, w_scale)
            ctx.state = state
            ctx.fmt_bwd = fmt_bwd
            ctx.x_shape = x.shape
            ctx.dims = (m, n, k, mp, np_)
            ctx.has_bias = bias is not None
            ctx.bias_dtype = bias.dtype if bias is not None else None
            ctx.is_train = advance
        return out_2d[:m, :n].reshape(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_out):
        x_qt, x_scale, w_qt, w_scale = ctx.saved_tensors
        m, n, k, mp, np_ = ctx.dims
        g_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        dx = None
        dw = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            g_q, g_qt, g_scale = ctx.state.g_ring.quantize_tensor(
                _pad2(g_2d, mp, np_),
                dtype=ctx.fmt_bwd,
                tdtype=ctx.fmt_bwd,
                advance=ctx.is_train,
            )
            if ctx.needs_input_grad[0]:
                dx = gemm(
                    g_q,
                    w_qt,
                    a_scale=g_scale,
                    b_scale=w_scale,
                    trans_a=False,
                    trans_b=True,
                )[:m, :k].reshape(ctx.x_shape)
            if ctx.needs_input_grad[1]:
                dw = gemm(
                    g_qt,
                    x_qt,
                    a_scale=g_scale,
                    b_scale=x_scale,
                    trans_a=False,
                    trans_b=True,
                )[:n, :k]
        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            dbias = g_2d.sum(dim=0).to(ctx.bias_dtype)
        return dx, dw, dbias, None, None, None, None, None


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    state: Optional[FP8LinearState] = None,
    recipe=None,
    fp8_format: Optional[Tuple[torch.dtype, torch.dtype]] = None,
    train: Optional[bool] = None,
) -> torch.Tensor:
    """FP8 linear over stateless quantize + gemm; ``state`` owns the scales.

    ``train`` decides whether amax rings advance; by default only grad-mode
    calls that need a gradient do, so recompute / eval passes are read-only.
    """
    from torch.distributed.tensor import DTensor

    if (
        isinstance(x, DTensor)
        or isinstance(weight, DTensor)
        or isinstance(bias, DTensor)
    ):
        raise NotImplementedError(
            "FP8 linear does not support DTensor (FSDP2/TP) operands yet; "
            "disable fp8_autocast or use BF16/FP32 compute precision"
        )
    if not _can_use_fp8(x, weight, bias):
        return _ORIG_F_LINEAR(x, weight, bias)
    if state is None:
        state = state_for_weight(weight)
    need_bwd = torch.is_grad_enabled() and (
        x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    )
    if train is None:
        train = need_bwd
    return _FP8LinearFn.apply(
        x, weight, bias, state, recipe, fp8_format, bool(train), bool(need_bwd)
    )
