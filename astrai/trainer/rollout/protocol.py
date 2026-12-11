"""Control-plane messages for local single-node rollout worker processes."""

from dataclasses import dataclass
from enum import Enum
from multiprocessing.connection import Connection
from typing import Any, Dict, List, Optional

from astrai.trainer.rollout.types import RawRollout


class MessageKind(str, Enum):
    MODEL_READY = "model_ready"
    READY = "ready"
    WEIGHT_SYNC = "weight_sync"
    WEIGHT_SYNC_ACK = "weight_sync_ack"
    GENERATE = "generate"
    RESULT = "result"
    ERROR = "error"
    STOP = "stop"


class RolloutProtocolError(RuntimeError):
    """A worker sent a malformed or out-of-order control message."""


@dataclass(frozen=True, slots=True)
class WorkerReady:
    cuda_graph_enabled: bool
    peak_gpu_memory: int


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    batch: Dict
    seeds: List[int]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    rollout: RawRollout
    generation_seconds: float
    peak_gpu_memory: int


_PAYLOAD_TYPES = {
    MessageKind.READY: WorkerReady,
    MessageKind.RESULT: GenerationResult,
}


@dataclass(frozen=True, slots=True)
class RolloutMessage:
    kind: MessageKind
    request_id: int
    round_id: Optional[int] = None
    policy_version: Optional[int] = None
    payload: Any = None

    def expect(
        self,
        kind: MessageKind,
        request_id: int,
        *,
        round_id: Optional[int] = None,
        policy_version: Optional[int] = None,
    ) -> None:
        """Validate a reply against its one outstanding worker command."""
        if self.kind != kind:
            raise RolloutProtocolError(f"unexpected rollout message {self.kind}")
        if self.request_id != request_id:
            raise RolloutProtocolError("wrong request ID")
        if round_id is not None and self.round_id != round_id:
            raise RolloutProtocolError("stale round ID")
        if policy_version is not None and self.policy_version != policy_version:
            raise RolloutProtocolError("wrong policy version")
        expected = _PAYLOAD_TYPES.get(kind)
        if expected is None:
            if self.payload is not None:
                raise RolloutProtocolError(f"{kind} must not carry a payload")
        elif not isinstance(self.payload, expected):
            raise RolloutProtocolError("invalid rollout payload")


def send_message(conn: Connection, message: RolloutMessage) -> None:
    conn.send(message)


def recv_message(conn: Connection) -> RolloutMessage:
    message = conn.recv()
    if not isinstance(message, RolloutMessage) or not isinstance(
        message.kind, MessageKind
    ):
        raise RolloutProtocolError("invalid rollout control message")
    return message
