"""In-process scheduling and worker execution interface.

No request lifecycle objects or core/worker imports belong in this module.
An identity includes an incarnation so a late result cannot hit a reused id.
"""

from dataclasses import dataclass
from typing import FrozenSet, Literal, NamedTuple, Optional, Tuple

from astrai.inference.types import SamplingParams


class RequestIdentity(NamedTuple):
    """Stable per-incarnation request address.

    Inheriting from ``NamedTuple`` delegates ``__hash__`` and ``__eq__`` to
    CPython's C-level tuple implementation, avoiding per-lookup Python
    overhead across scheduler hot maps.
    """

    request_id: str
    incarnation: str


@dataclass(frozen=True)
class ExecutionRequest:
    identity: RequestIdentity
    prompt_ids: Tuple[int, ...]
    input_token_id: int
    position: int
    num_tokens: int
    phase: Literal["prefill", "decode", "score"]
    sampling: SamplingParams = SamplingParams()
    # Only frequency-penalty execution needs a host output-history snapshot.
    output_ids: Tuple[int, ...] = ()
    in_thinking: bool = False
    thinking_steps: int = 0
    cont_len: int = 0
    cache_slot: int = -1

    @property
    def request_id(self) -> str:
        return self.identity.request_id

    @property
    def materialized_end(self) -> int:
        return self.position + self.num_tokens

    @property
    def samples(self) -> bool:
        return self.phase == "decode" or (
            self.phase == "prefill" and self.materialized_end == len(self.prompt_ids)
        )


@dataclass(frozen=True)
class SchedulerOutput:
    step_id: int
    policy_version: int
    requests: Tuple[ExecutionRequest, ...]
    return_logprobs: bool = False

    @property
    def request_ids(self) -> Tuple[str, ...]:
        return tuple(r.request_id for r in self.requests)

    @property
    def identities(self) -> Tuple[RequestIdentity, ...]:
        cached = self.__dict__.get("_identities_cache")
        if cached is None:
            cached = tuple(r.identity for r in self.requests)
            object.__setattr__(self, "_identities_cache", cached)
        return cached

    @property
    def _identity_set(self) -> FrozenSet:
        # Commit-side membership checks use this instead of rebuilding a
        # set from the tuple on every pending commit.
        cached = self.__dict__.get("_identity_set_cache")
        if cached is None:
            cached = frozenset(self.identities)
            object.__setattr__(self, "_identity_set_cache", cached)
        return cached

    def select(self, requests) -> "SchedulerOutput":
        return SchedulerOutput(
            self.step_id, self.policy_version, tuple(requests), self.return_logprobs
        )


@dataclass(frozen=True)
class RequestOutput:
    identity: RequestIdentity
    materialized_end: int
    token_id: Optional[int] = None
    logprob: Optional[float] = None


@dataclass(frozen=True)
class ModelRunnerOutput:
    step_id: int
    policy_version: int
    results: Tuple[RequestOutput, ...]
