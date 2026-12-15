# Rotary Embedding

Native kernel: `csrc/rotary_emb/{entry.cpp,kernels.cu}`. Python operator: `astrai.extension.rotary.rotary_emb`. Dispatch: `astrai.extension.rotary.apply_rotary_emb`.

## Math contract

Two coordinate pairing layouts are selected by `interleaved` (default `True`):

- `interleaved=True`: adjacent pairs `(x[2i], x[2i+1])` with `(c, s) = freqs_cis[..., i, :]`.
- `interleaved=False`: half-split pairs `(x[i], x[i + dim/2])` (HuggingFace / NeoX `rotate_half` convention) with `(c, s) = freqs_cis[..., i, :]`.

For each pair `(e, o)` and frequency pair `(c, s)`, forward returns `(e*c - o*s, e*s + o*c)`. Given upstream gradient `(de, do)`, backward returns `(de*c + do*s, do*c - de*s)`. The backward kernel needs `freqs_cis` only; autograd does not save the input or forward output.

The CUDA path accepts `BF16`, `FP16`, or `FP32` packed `[tokens, heads, dim]` or dense `[batch, seq, heads, dim]` input, FP32 frequencies with matching token axes (or batch-1 broadcast `[1, seq, dim/2, 2]` for 4D inputs) and `[dim/2, 2]` pair axes, and any positive even head dimension. The innermost input dimension must be contiguous; outer strides may differ, including partial rotary slices and strided head views. The kernel uses 128-bit vectorized loads/stores (`uint4` / `float4`, falling back to 64-bit and scalar when unaligned or for odd-half dims), a division-free 3D `(chunk, head, token)` block layout, register-level `freqs_cis` reuse across heads, and `int64_t` indexing. Forward and backward each use one CUDA launch.

The frequency tensor is treated as fixed. If it requires a gradient, dispatch uses the Torch implementation. Unsupported device, dtype, shape, or input layout also use Torch in auto mode; an explicit `rotary="cuda"` selection raises an error when unsupported. The fused operator provides a first-order gradient for the input.

## RTX 5090 measurement

RTX 5090 (`sm_120a`, GDDR7 peak `1792 GB/s`, measured `x.clone()` DRAM ceiling `1528 GB/s`), BF16:

| Case | Mode | `x.clone()` | Fused CUDA | vs `torch.compile` | Eff BW (% of `clone` ceiling) |
|---|---|---:|---:|---:|---:|
| `1×1×32×128` (decode) | interleaved / half | 6.09 µs | **6.62 / 6.56 µs** | 6.0×–7.3× | Launch-bound |
| `1×2048×32×128` (prefill, L2) | interleaved / half | 8.27 µs | **8.25 / 8.28 µs** | 5.6×–5.9× | 4192 / 4178 GB/s |
| `4×4096×32×128` | interleaved / half | 175.7 µs | **182.9 / 182.1 µs** | 1.07×–1.08× | 1513 / 1521 GB/s (99.0–99.5%) |
| `4×4096×64×128` | interleaved / half | 351.2 µs | **359.2 / 359.2 µs** | 1.04× | 1518 / 1518 GB/s (99.3%) |
| `4×8192×32×128` | interleaved / half | 351.5 µs | **364.7 / 363.5 µs** | 1.04× | 1518 / 1523 GB/s (99.4–99.7%) |

Training benchmark (`csrc/bench/benchmark_rotary_training.py --shape 4x2048x16x128 --warmup 10 --iterations 100 --trials 3`):

| Path | Peak allocation | Eager | CUDA Graph |
|---|---:|---:|---:|
| Torch | 224 MiB | 1214.55 µs | 1208.67 µs |
| Fused CUDA | 64 MiB | 134.69 µs | 76.68 µs |

The fused path uses 71.4% less peak allocated memory in this case. These are operator-level measurements on one RTX 5090, not model throughput.
