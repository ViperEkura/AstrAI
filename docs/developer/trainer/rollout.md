# Rollout path

Rollout turns prompt batches into scored, versioned `RolloutResult` batches for
online objectives (`online_grpo`, `online_ppo`, `online_dpo`). The backend owns
execution placement, `RolloutGenerator` formats and decodes, `RolloutRunner`
scores and validates policy versions, and `Trainer` feeds the scored batch to
the strategy.

```mermaid
flowchart LR
    Setup[configure_rollout] --> Context[TrainContext.rollout]
    Context --> Runner[RolloutRunner]
    Trainer --> Runner
    Runner --> Generator[RolloutGenerator]
    Generator --> Backend[RolloutBackend]
    Runner --> Reward[BaseRewardModel]
    Runner --> Result[RolloutResult]
    Result --> Trainer
    Trainer --> Strategy[BaseStrategy]
```

## Source modules

| Module | Responsibility |
| --- | --- |
| `backend.py` | `ColocatedBackend` (shared learner weights) and `ReplicaBackend` (worker replica) |
| `rollout/types.py` | `RawRollout` (`select`/`merge`), `RolloutResult`, `SamplingParams`, `slice_batch`, `slice_seeds`, `BaseRewardModel` |
| `rollout/generator.py` | Prompt rendering (`messages`, per-sample `tools`, `enable_thinking`), closure caps, grouped generation, decoding, `extra_info` propagation |
| `rollout/reward.py` | `score_rollout_rewards`, `FunctionRewardModel`, `OpenAIJudgeRewardModel`, dynamic `build_reward_factory` (`module:name` or `path.py:name`) |
| `rollout/runner.py` | `RolloutRunner` (sync generation + optional dynamic sampling + version checks) and `RolloutEvaluator` (online validation) |
| `rollout/setup.py` | Single-node backend assembly and `ResolvedAsyncRolloutConfig` resolution |
| `rollout/async_round.py` | `AsyncRoundCoordinator`: round scheduling, reply validation, prefetch |
| `rollout/worker.py` | Spawned frozen CUDA inference replica executing batched requests |
| `rollout/protocol.py` | Versioned `mp.Pipe` messages and result envelopes |
| `rollout/nccl_transport.py` | Dedicated learner-to-worker NCCL weight broadcast channel |

## Placement, prompts and version boundary

`ColocatedBackend` wraps the learner model in-process (zero weight-copy cost)
for synchronous online training and DDP. `ReplicaBackend` runs inside spawned
CUDA workers for `rollout_mode="async_round"`. Both implement `RolloutBackend`
so `RolloutGenerator` stays agnostic to placement.

`RolloutGenerator` accepts prompt batches produced by `PromptDataset` +
`prompt_collate_fn` (or any custom dataset emitting `messages` or `instruction`
lists). Per-sample `tools` and `enable_thinking` (falling back to
`SamplingParams.enable_thinking`) are forwarded to `apply_chat_template`.
When `tools` are supplied or the rendered prompt prefills `<think>`, the
generator preserves `tools` and `prefilled_think=True` inside
`RawRollout.extra_info` so external reward plugins can validate tool calls and
detect unclosed thinking blocks. Optional `ensure_token_closure` and
`thinking_budget` resolve per-request `BlockCap` schedules via
`astrai.inference.caps.resolve_closure_caps`.

`Trainer` performs actor updates inside `rollout.apply_weight_update(...)`,
which advances the monotonic `policy_version` and invalidates KV prefix caches
under the backend snapshot lock. `RolloutRunner.__call__` validates
`policy_version` and `max_policy_lag`, scores trajectories through
`BaseRewardModel`, and optionally resamples zero-variance groups when
`dynamic_sampling=True`. Online validation uses `RolloutEvaluator` with
independent `val_*` sampling overrides.

For `async_round` startup, overlap, NCCL broadcasts, failure and resume
semantics, see [async_round.md](async_round.md).
