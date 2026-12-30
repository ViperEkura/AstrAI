# Core Layer

`astrai/inference/core/` owns request lifecycle and logical KV accounting.
It runs in the same process as the model and trainer. The frontend receives
token-ID events; model execution consumes neutral data contracts.

## Driver and scheduler

`EngineLoop` owns the execution loop, tokenized request execution and scoring
entry points, pending execution handles, policy version boundary, `Scheduler` and
`GPUModelRunner`. `Scheduler` owns request queues, logical KV state, planning
and result application. It never holds or invokes `EngineLoop` or the model
runner. `Scheduler._plan_step` builds execution entries and reports KV extension
failures; `EngineLoop` submits plans and drains results.

This separates orchestration from scheduling policy: changing admission or
prefill windows should not change GPU submission and shutdown. Planning works directly
with scheduler-owned requests and KV reservations; it is not a second
training or inference loop.

```mermaid
classDiagram
    direction TB
    class EngineLoop {
        start() / stop()
        submit() / run() / score()
        tick() / drain()
        policy operation lock
    }
    class Scheduler {
        enqueue()
        cancel()
        schedule() / update_from_output()
    }
    class GPUModelRunner {
        execute_model(plan)
        execute_score()
    }
    class CacheManager {
        alloc(requests, ends)
        commit(requests, ends)
        free(requests)
    }
    class PolicyVersionGuard {
        RLock
        monotonic policy version
        apply_weight_update()
    }

    EngineLoop *-- Scheduler
    EngineLoop *-- GPUModelRunner
    EngineLoop *-- PolicyVersionGuard
    Scheduler *-- CacheManager
    CacheManager --> BlockPool : owns reservations
    class Request {
        cache_slot
        cached_tokens
        execution(phase, position, num_tokens)
    }
    class ExecutionRequest {
        cache_slot
        position
        num_tokens
    }
    class InferenceWorkspace {
        bind(pool, entries)
    }
    Scheduler --> Request : update progress
    Request ..> ExecutionRequest : snapshot
    GPUModelRunner --> InferenceWorkspace : bind execution entries
    InferenceWorkspace --> BlockPool : gather physical page rows
```

The scheduler owns one request registry, waiting/running queues and terminal
accounting. EngineLoop's operation lock serializes mutations. Scoring requests
use the same registry without entering generation queues. Cancelled in-flight
requests remain registered until execution retires, protecting their IDs and KV.

The mutable `Request` belongs to the core. Planning captures an execution
snapshot; worker execution must not read a changing request or append to its
output. Result application validates execution/request identity and policy
version, then advances the corresponding live request. Reapplying a result
must not append the same token twice.

`Scheduler` is tokenizer-free: callers construct immutable `RequestSpec`
values (token IDs, `SamplingParams`, `max_tokens`, `eos_token_ids`),
`EngineLoop` materializes `Request` objects via `Request.from_spec(...)`,
and `Scheduler.enqueue(...)` validates and registers each batch atomically
so a bad request cannot leave a valid prefix registered.

`EngineLoop.run(specs, return_logprobs=...)` is the synchronous token-ID API
used by training rollout backends (`ColocatedBackend` / `ReplicaBackend`).
It returns structured `List[GenerationResult]` in input order through the
same `Scheduler.schedule()` and dispatch/drain path as serving.

## Execution and event ordering

A step has three distinct responsibilities:

1. **Plan:** choose request windows and reserve the required KV resources.
2. **Execute:** submit the immutable plan; preserve its association with all
   execution handles, including multiple backend groups.
3. **Apply:** materialize the result, match it by identity, update request
   state and emit accepted token/terminal events.

Controlled decode overlap can submit a later step before an earlier result
is applied. Therefore an optimistic scheduling cursor is not proof that all
its KV is complete, and it is not an output-token count. Cancellation and
EOS may cause an already-submitted token to be discarded. That execution
still has to retire before its pages, result slots or request slots are
reused.

A change in the running batch drains prior work through the same result
application and event path. Draining is not merely a synchronization call:
any accepted tokens produced by the drained executions must be delivered.
Stopping similarly drains or safely retires in-flight work before clearing
request/KV state. A timed-out join retains the live thread and its state;
a second loop must not be started over it.

## KV page allocation

`BlockPool` owns the KV tensors and the request page table. A contiguous pool
fills each slot's fixed page IDs at construction. For a paged pool,
`CacheManager` reserves and releases physical pages using the pool's allocator.
When pages hold multiple tokens, a radix index tracks reusable full prefixes.

The request page table publishes newly allocated page IDs and increments its
version. Each workspace gathers the rows for its current batch when the ordered
slots or the table version change. Across a page crossing, the destination
address stays stable for CUDA Graph replay.

The manager has three batched request lifecycle operations. All ends count tokens
from the beginning of the request and are exclusive.

| Call | Contract |
| --- | --- |
| `alloc(requests, ends=None)` | Reserve through each end, defaulting to its prompt length. Return one success flag per input, in order. New requests receive their cache slot and cached prompt length. Under pressure, a failed request retains its existing reservation. |
| `commit(requests, ends)` | After the execution fence, index newly completed whole pages. Repeated or older ends are harmless. The sampled token becomes eligible after a subsequent forward consumes it. |
| `free(requests)` | After all in-flight work retires, release request slots and page references. Stale request identities cannot release a newer incarnation. |

Radix re-recording must preserve valid descendants, and removal of an
ancestor must not leave descendants advertised by the reverse index. Physical
allocator references and prefix-index reachability are separate invariants.

Both layouts preallocate a GPU arena. Paged allocation currently
reserves prompt pages at admission; chunking limits computation, not that
initial reservation. Combined prefill/decode budgets, progressive prompt allocation and
recompute preemption are not introduced by this ownership refactor.

### Cache binding boundary

`Request.execution` snapshots the slot, position and token count in an immutable
`ExecutionRequest`. The runner passes the ordered entries and pool to
`InferenceWorkspace.bind`. The workspace gathers page rows when the slot order or
the table version changes. Decode uses one tensor for RoPE positions and attention
past lengths. Prefill builds query offsets from the per-request token counts.
The same cache view is reused across model layers.

When every prefill entry starts at position 0, `bind` can additionally mark a
direct-K/V prefill and derive packed query offsets and physical cache slots.
The GQA path still writes the paged cache, but attends over the input K/V
directly; continuation chunks, prefix-cache hits and mixed-history batches keep
the paged attention path.

## Policy versioning

`PolicyVersionGuard` remains the train/serve protocol: an RLock protects
in-place weight mutation and monotonically increasing versions. Every weight
commit invalidates KV from older weights. Execution plans carry the actual
version; a stale result cannot be applied as a new-version token.

Generation, scoring, admission and weight mutation use the same operation
boundary. Weight mutation requires a stopped/drained engine with no queued
requests. Colocated rollout holds the snapshot boundary around eval-mode
entry, generation and restoration. Replica publishers enter the receiving
backend's mutation boundary **before** copying weights, rather than copying
first and validating the version afterward.

No process boundary or model copy is added for colocated rollout. Existing
Rollout token/logprob results and the policy-version API remain the
training-facing interface.
