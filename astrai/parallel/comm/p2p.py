"""Batched point-to-point communication for pipeline stages."""

from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor


class P2PCommunicator:
    """Point-to-point transport across adjacent stages in one pipeline group."""

    def __init__(
        self,
        pp_group: dist.ProcessGroup,
        stage_index: int,
        num_stages: int,
        device: torch.device,
    ):
        self.pp_group = pp_group
        self.stage_index = stage_index
        self.num_stages = num_stages
        self.device = device
        self._warmed_up = False

    def _ensure_initialized(self) -> None:
        if self._warmed_up:
            return
        if self.num_stages > 2 and dist.get_backend(self.pp_group) == "nccl":
            dist.all_reduce(
                torch.zeros(1, dtype=torch.int8, device=self.device),
                group=self.pp_group,
            )
        self._warmed_up = True

    def _run_ops(self, ops: List[dist.P2POp]) -> None:
        if not ops:
            return
        self._ensure_initialized()
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()

    def _bidirectional(
        self,
        send_tensor: Tensor,
        send_peer: int,
        recv_shape: Tuple[int, ...],
        recv_dtype: torch.dtype,
        recv_peer: int,
    ) -> Tensor:
        recv_tensor = torch.empty(recv_shape, dtype=recv_dtype, device=self.device)
        send_op = dist.P2POp(
            dist.isend,
            send_tensor.contiguous(),
            group=self.pp_group,
            group_peer=send_peer,
        )
        recv_op = dist.P2POp(
            dist.irecv,
            recv_tensor,
            group=self.pp_group,
            group_peer=recv_peer,
        )
        ops = [send_op, recv_op] if self.stage_index % 2 == 0 else [recv_op, send_op]
        self._run_ops(ops)
        return recv_tensor

    def send_forward(self, tensor: Tensor) -> None:
        self._run_ops(
            [
                dist.P2POp(
                    dist.isend,
                    tensor.contiguous(),
                    group=self.pp_group,
                    group_peer=self.stage_index + 1,
                )
            ]
        )

    def recv_forward(self, shape: Tuple[int, ...], dtype: torch.dtype) -> Tensor:
        tensor = torch.empty(shape, dtype=dtype, device=self.device)
        self._run_ops(
            [
                dist.P2POp(
                    dist.irecv,
                    tensor,
                    group=self.pp_group,
                    group_peer=self.stage_index - 1,
                )
            ]
        )
        return tensor

    def send_backward(self, tensor: Tensor) -> None:
        self._run_ops(
            [
                dist.P2POp(
                    dist.isend,
                    tensor.contiguous(),
                    group=self.pp_group,
                    group_peer=self.stage_index - 1,
                )
            ]
        )

    def recv_backward(self, shape: Tuple[int, ...], dtype: torch.dtype) -> Tensor:
        tensor = torch.empty(shape, dtype=dtype, device=self.device)
        self._run_ops(
            [
                dist.P2POp(
                    dist.irecv,
                    tensor,
                    group=self.pp_group,
                    group_peer=self.stage_index + 1,
                )
            ]
        )
        return tensor

    def send_forward_recv_backward(
        self,
        send_tensor: Tensor,
        recv_shape: Tuple[int, ...],
        dtype: torch.dtype,
    ) -> Tensor:
        next_stage = self.stage_index + 1
        return self._bidirectional(
            send_tensor, next_stage, recv_shape, dtype, next_stage
        )

    def send_backward_recv_forward(
        self,
        send_tensor: Tensor,
        recv_shape: Tuple[int, ...],
        dtype: torch.dtype,
    ) -> Tensor:
        prev_stage = self.stage_index - 1
        return self._bidirectional(
            send_tensor, prev_stage, recv_shape, dtype, prev_stage
        )

    def sum_tied_gradient(self, grad: Tensor) -> None:
        peer = self.num_stages - 1 if self.stage_index == 0 else 0
        peer_grad = self._bidirectional(grad, peer, tuple(grad.shape), grad.dtype, peer)
        grad.add_(peer_grad)

    def send_backward_scalar(self, value: float) -> None:
        tensor = torch.tensor([value], dtype=torch.float32, device=self.device)
        self.send_backward(tensor)

    def recv_backward_scalar(self) -> float:
        tensor = self.recv_backward((1,), torch.float32)
        return float(tensor.item())

    def broadcast_from_last(self, tensor: Optional[Tensor]) -> Tensor:
        last = self.num_stages - 1
        if tensor is None:
            tensor = torch.zeros((), device=self.device)
        dist.broadcast(tensor, group=self.pp_group, group_src=last)
        return tensor
