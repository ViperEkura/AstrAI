"""CPU regression tests for GEMM runtime autotuner candidate filtering."""

from astrai.extension.gemm.autotune import GemmAutotuner


def test_candidates_unpacks_twelve_field_tile_vocabulary():
    """Regression for #162: tile_vocabulary() yields 12-field Tile tuples."""
    tuner = GemmAutotuner(max_shapes=4, trigger=1)
    tuner._facts = {"smem_max": 100_000}
    tuner._perf_of = {("torch.bfloat16", "torch.bfloat16"): 0}
    # 12 fields matching gemm/plan.py::Tile:
    # (crosswise, ba, bb, cta, k_stages, k_tile, bm, bn, wm, wn, threads, smem)
    tuner._vocab = [
        (0, 2, 2, 1, 3, 64, 128, 128, 2, 2, 128, 65_536),  # matches
        (1, 2, 2, 2, 3, 64, 128, 128, 2, 2, 128, 65_536),  # wrong crosswise
        (0, 1, 1, 3, 4, 128, 128, 128, 2, 2, 128, 65_536),  # wrong widths
        (0, 2, 2, 4, 4, 64, 128, 256, 2, 2, 128, 200_000),  # exceeds smem_max
    ]
    key = (128, 256, 512, 1, 0, "torch.bfloat16", "torch.bfloat16")
    candidates = tuner._candidates(key)
    assert len(candidates) == 1
    row = candidates[0]
    assert (row.cta, row.k_stages, row.k_tile) == (1, 3, 64)
    assert (row.m_min, row.m_max, row.n_min, row.n_max) == (127, 128, 255, 256)
