"""Pure data instruction schedules for pipeline parallelism."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple


class OpKind(Enum):
    FORWARD = "forward"
    BACKWARD = "backward"
    SEND_ACT = "send_act"
    RECV_ACT = "recv_act"
    SEND_GRAD = "send_grad"
    RECV_GRAD = "recv_grad"
    SEND_FWD_RECV_BWD = "send_fwd_recv_bwd"
    SEND_BWD_RECV_FWD = "send_bwd_recv_fwd"


@dataclass(frozen=True)
class ScheduleOp:
    """One atomic compute or P2P operation in a pipeline schedule."""

    kind: OpKind
    mb: int
    recv_mb: Optional[int] = None


def build_1f1b_schedule(
    num_microbatches: int, stage_index: int, num_stages: int
) -> Tuple[ScheduleOp, ...]:
    """Build a non-interleaved 1F1B instruction stream for one pipeline stage."""
    if num_stages < 2:
        raise ValueError(f"1F1B schedule requires num_stages >= 2, got {num_stages}")
    if not 0 <= stage_index < num_stages:
        raise ValueError(
            f"stage_index {stage_index} out of range for num_stages={num_stages}"
        )
    if num_microbatches < 1:
        raise ValueError(f"num_microbatches must be positive, got {num_microbatches}")

    is_first = stage_index == 0
    is_last = stage_index == num_stages - 1
    warmup = min(num_stages - stage_index - 1, num_microbatches)
    remaining = num_microbatches - warmup
    ops: List[ScheduleOp] = []

    for mb in range(warmup):
        if not is_first:
            ops.append(ScheduleOp(OpKind.RECV_ACT, mb))
        ops.append(ScheduleOp(OpKind.FORWARD, mb))
        if not is_last:
            ops.append(ScheduleOp(OpKind.SEND_ACT, mb))

    if remaining > 0 and not is_first:
        ops.append(ScheduleOp(OpKind.RECV_ACT, warmup))

    for step in range(remaining):
        fwd_mb = warmup + step
        bwd_mb = step
        is_last_steady = step == remaining - 1

        ops.append(ScheduleOp(OpKind.FORWARD, fwd_mb))
        if is_last:
            ops.append(ScheduleOp(OpKind.BACKWARD, bwd_mb))
            if not is_last_steady:
                ops.append(ScheduleOp(OpKind.SEND_BWD_RECV_FWD, bwd_mb, fwd_mb + 1))
            else:
                ops.append(ScheduleOp(OpKind.SEND_GRAD, bwd_mb))
        else:
            ops.append(ScheduleOp(OpKind.SEND_FWD_RECV_BWD, fwd_mb, bwd_mb))
            ops.append(ScheduleOp(OpKind.BACKWARD, bwd_mb))
            if not is_first:
                if not is_last_steady:
                    ops.append(ScheduleOp(OpKind.SEND_BWD_RECV_FWD, bwd_mb, fwd_mb + 1))
                else:
                    ops.append(ScheduleOp(OpKind.SEND_GRAD, bwd_mb))

    for mb in range(remaining, num_microbatches):
        if not is_last:
            ops.append(ScheduleOp(OpKind.RECV_GRAD, mb))
        ops.append(ScheduleOp(OpKind.BACKWARD, mb))
        if not is_first:
            ops.append(ScheduleOp(OpKind.SEND_GRAD, mb))

    return tuple(ops)
