"""Newton-Schulz symmetric BLAS kernels, plans, and recurrence."""

from astrai.extension.newton_schulz import binding, ops, plan
from astrai.extension.newton_schulz.ops import (
    newton_schulz,
    select,
    symm_dispatcher,
    symm_out,
    syrk_dispatcher,
    syrk_out,
)
from astrai.extension.newton_schulz.plan import (
    Plan,
    configure,
    layout,
    override,
    probe,
    revision,
    supports,
)

__all__ = [
    "Plan",
    "binding",
    "configure",
    "layout",
    "newton_schulz",
    "ops",
    "override",
    "plan",
    "probe",
    "revision",
    "select",
    "supports",
    "symm_dispatcher",
    "symm_out",
    "syrk_dispatcher",
    "syrk_out",
]
