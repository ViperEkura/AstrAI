# Architecture

This page describes module boundaries, ownership and execution flow.
Boxes group classes by responsibility; arrows show calls, ownership or data
contracts. Detailed fields and signatures remain in source.

## System overview

CLI tools resolve configuration and call the same Python components used by
applications. Training owns updates; inference owns request execution. They share
model, tokenizer, serialization and kernel infrastructure.

```mermaid
flowchart TB
    subgraph Entrypoints["Entrypoints"]
        Prep["preprocess.py"]
        TrainCLI["train.py / Python"]
        HTTP["server.py / HTTP"]
        Python["Python / demos"]
    end
    subgraph DataPreparation["Data preparation"]
        Pipeline["Preprocessing pipeline"]
        Data["Binary records and metadata"]
        Loader["Dataset and DataLoader"]
    end
    subgraph Training["Training"]
        Trainer["Trainer"]
        Rollout["Rollout backend"]
    end
    subgraph Inference["Inference"]
        Protocol["Protocol adapters"]
        Frontend["Frontend"]
        Core["Core"]
        Runner["Runner"]
    end
    subgraph Shared["Shared infrastructure"]
        Model["Model execution"]
        Tokenizer["Tokenizer"]
        Extension["Backend dispatch and kernels"]
        Checkpoint["Checkpoint serialization"]
    end

    Prep --> Pipeline
    Pipeline --> Data
    TrainCLI --> Trainer
    Data --> Loader
    Loader --> Trainer
    HTTP --> Protocol
    Python --> Frontend
    Protocol --> Frontend
    Frontend --> Core
    Core --> Runner
    Trainer --> Model
    Runner --> Model
    Trainer --> Rollout
    Rollout --> Core
    Pipeline --> Tokenizer
    Frontend --> Tokenizer
    Model --> Extension
    Trainer --> Checkpoint
```

The arrows show calls or data flow, not separate processes. A local training
launcher creates one process per configured distributed rank. Within an
inference instance, Frontend, Core and Runner are in-process layers. Async rollout
creates separate replica processes, each with its own inference instance.

Entrypoints translate user settings into calls. Data preparation produces the
records consumed by training; training owns updates and inference owns request
execution. Shared infrastructure provides computation, tokenization and
serialization without owning either execution loop. The protocol adapter is an
entrypoint around the three-layer inference engine.

## Training

### Construction and lifetime

The CLI merges defaults, YAML and explicit flags into validated configuration.
`ComponentSpec(type, params)` selects training components; construction occurs
inside each rank, after device and topology setup. `TrainContextBuilder` loads
the selected state and assembles runtime objects. `TrainSession` takes ownership
only once a context exists.

This separates serializable settings from live resources such as loaders,
process groups and rollout workers. A builder failure cleans up partially created
rollout resources; a session failure follows the normal shutdown plan.
See [construction lifecycle](trainer/lifecycle.md) for the exact order.

### Module relationships

```mermaid
classDiagram
    direction TB
    namespace Lifecycle {
        class TrainSession
        class TrainContextBuilder
        class Trainer
        class TrainContext
    }
    namespace UpdateExecution {
        class BaseStrategy
        class BaseExecutor
        class Optimizer
        class LRScheduler
    }
    namespace Rollout {
        class RolloutRunner
        class RolloutGenerator
        class RolloutEvaluator
    }
    namespace CallbacksAndPersistence {
        class MetricCallback
        class CheckpointCallback
        class GradientClippingCallback
        class MetricHistory
        class Checkpoint
    }

    Trainer --> TrainSession : run lifetime
    TrainSession --> TrainContextBuilder : construct
    TrainContextBuilder --> TrainContext : assemble and restore
    Trainer --> TrainContext : update state
    Trainer --> BaseStrategy : prepare, loss and after_update
    Trainer --> BaseExecutor : backward and synchronization
    TrainContext *-- RolloutRunner : sync or async generation
    TrainContext *-- RolloutEvaluator : online validation
    Trainer --> RolloutRunner : collect and apply_weight_update
    RolloutRunner --> RolloutGenerator : generate and score groups
    Trainer --> Optimizer : actor update
    Trainer --> LRScheduler : advance after update
    Trainer --> MetricCallback : pre-update hook
    Trainer --> GradientClippingCallback : pre-update hook
    Trainer --> CheckpointCallback : publication hooks
    GradientClippingCallback --> BaseExecutor : clip gradients
    TrainContext *-- MetricHistory : run-owned history
    MetricCallback --> MetricHistory : stage measurements
    CheckpointCallback --> MetricHistory : snapshot and acknowledge
    CheckpointCallback --> Checkpoint : publish
```

The four groups describe collaborators, not four sequential training stages.
Lifecycle owns the run, UpdateExecution performs requested algorithm and gradient
operations, Rollout supplies generated data, and CallbacksAndPersistence
contains callback hooks and committed history. `Trainer` coordinates them;
the other groups do not create independent update loops.

- `Trainer` owns global data windows, optimizer updates and committed counters.
- `TrainContextBuilder` resolves components inside each rank; `TrainSession`
  owns startup and ordered cleanup.
- Strategies compute objectives. Executors perform requested parallel operations;
  they do not hide an independent optimizer-step counter.
- Metric and checkpoint callbacks share context-owned history, with no references
  to each other. A checkpoint publishes only at a safe committed boundary.
- Optimizers and schedulers are ordinary PyTorch-compatible objects.
  Precision wrappers and state placement are described in
  [configuration](trainer/configuration.md), not encoded in callback order.

See [lifecycle](trainer/lifecycle.md), [strategies](trainer/strategy.md),
[callbacks](trainer/callbacks.md) and [rollout](trainer/rollout.md).

### Parallelism architecture

`astrai/parallel/` follows DeepSpeed's three-tier separation of responsibilities
(`launcher/`, `comm/`, `runtime/`, including `runtime/pipe/`) while remaining
built directly on PyTorch 2.x FSDP2, DTensor, and a TorchTitan-style unified
parallelization pipeline (`parallelizer.py`). There is no runtime dependency on
DeepSpeed.

External callers (`Trainer`, callbacks, `TrainContext`) interact with
`BaseExecutor` as a single facade (`runtime/engine.py`). Step scheduling
(`GradAccumSchedule` and `Pipeline1F1BSchedule`), pipeline boundaries, and
gradient synchronization remain encapsulated inside the executor.

#### Layered system view

```mermaid
flowchart TB
    subgraph L1["L1. Entrypoints and Launcher"]
        CLI_T["scripts/tools/train.py"]
        CLI_I["scripts/tools/generate.py / server.py"]
        CLI_D["scripts/tools/preprocess.py"]
        LNCH["parallel/launcher/ (launch.py)"]
    end

    subgraph L2["L2. Config and Validation"]
        TC["TrainConfig + ModelConfig"]
        PC["ParallelConfig (dp, pp, cp, tp)"]
        AC["ActivationCheckpointingConfig"]
        VAL["validate_parallel_plan"]
    end

    subgraph L3["L3. Runtime and Engine Facade"]
        BLD["TrainContextBuilder / TrainContext"]
        TRN["Trainer and Callbacks"]
        ENG["parallel/runtime/engine.py (BaseExecutor + StepSchedule)"]
        INF["InferenceEngine / server / worker"]
    end

    subgraph L4["L4. Parallelism and Communication Subsystems"]
        COMM["parallel/comm/ (dist, topology, p2p)"]
        PAR["parallel/runtime/parallelizer.py"]
        GRAD["parallel/runtime/gradients.py"]
        DP["parallel/runtime/dp.py (DDP / FSDP2)"]
        TP["parallel/runtime/tp.py (DTensor)"]
        CP["parallel/runtime/cp.py (CPState)"]
        PIPE["parallel/runtime/pipe/ (stage, engine)"]
        STRAT["trainer/strategy/ and rollout"]
    end

    subgraph L5["L5. Shared Compute, Data and IO"]
        MOD["model/ (incl. masking.py)"]
        OPT["optimization/ (optimizer, scheduler, offload, partition, precision)"]
        EXT["extension/ and csrc/ (CUDA kernels)"]
        SER["serialization/ (checkpoint)"]
        DAT["data/ and tokenize/"]
        CACHE["inference/ (cache, core)"]
    end

    CLI_T --> LNCH
    CLI_T --> TC
    CLI_I --> TC
    CLI_I --> INF
    CLI_D --> DAT

    TC --> PC
    TC --> AC
    PC --> VAL
    AC --> VAL
    LNCH --> COMM

    TC --> BLD
    VAL --> BLD
    BLD --> TRN
    BLD --> PAR
    BLD --> ENG
    TRN --> ENG
    TRN --> STRAT

    ENG --> COMM
    ENG --> GRAD
    ENG --> CP
    ENG --> PIPE
    DP --> ENG
    DP --> GRAD
    PAR --> COMM
    PAR --> ENG
    PAR --> TP
    PAR --> PIPE
    PIPE --> COMM
    PIPE --> GRAD
    PIPE --> CP
    PIPE --> TP
    STRAT --> CP
    STRAT --> INF

    PAR --> MOD
    PIPE --> MOD
    TP --> MOD
    OPT --> GRAD
    OPT --> COMM
    MOD --> EXT
    STRAT --> DAT
    INF --> MOD
    INF --> CACHE
    TRN --> SER
    OPT --> SER
```

#### Internal dependency graph (DAG)

All runtime imports inside `astrai/parallel/` are top-level and strictly
acyclic (`runtime/pipe/engine.py` references `BaseExecutor` only under
`TYPE_CHECKING`):

```mermaid
flowchart TB
    DIST["comm/dist.py"]
    TOPO["comm/topology.py"]
    P2P["comm/p2p.py"]
    LAUNCH["launcher/launch.py"]

    GRAD["runtime/gradients.py"]
    CP["runtime/cp.py"]
    TP["runtime/tp.py"]
    PSTAGE["runtime/pipe/stage.py"]
    PENGINE["runtime/pipe/engine.py"]
    ENGINE["runtime/engine.py"]
    DP["runtime/dp.py"]
    PAR["runtime/parallelizer.py"]

    DIST --> TOPO
    TOPO --> P2P
    DIST --> LAUNCH

    TOPO --> CP
    TOPO --> TP
    DIST --> PSTAGE
    TOPO --> PSTAGE

    P2P --> PENGINE
    GRAD --> PENGINE
    CP --> PENGINE
    TP --> PENGINE
    PSTAGE --> PENGINE

    DIST --> ENGINE
    TOPO --> ENGINE
    GRAD --> ENGINE
    CP --> ENGINE
    PSTAGE --> ENGINE
    PENGINE --> ENGINE

    DIST --> DP
    TOPO --> DP
    GRAD --> DP
    ENGINE --> DP

    TOPO --> PAR
    ENGINE --> PAR
    TP --> PAR
    PSTAGE --> PAR
```

#### DeepSpeed concept mapping

| DeepSpeed component | Responsibility | AstrAI implementation |
| :--- | :--- | :--- |
| `deepspeed/launcher/` | Process spawning, signal forwarding and cleanup | `astrai/parallel/launcher/launch.py` and `LauncherConfig` |
| `deepspeed/comm/` | Process-group init, rank helpers, mesh topology and P2P | `astrai/parallel/comm/{dist,topology,p2p}.py` |
| `DeepSpeedConfigModel` | Strict, serializable hierarchical config | `TrainConfig`, `ParallelConfig(dp, pp, cp, tp)`, `ActivationCheckpointingConfig`, `ModelConfig` |
| `deepspeed.initialize` | Build-time model parallelization pipeline | `TrainContextBuilder` and `astrai/parallel/runtime/parallelizer.py` |
| `deepspeed/runtime/engine.py` | Single execution facade hiding parallel schedules | `astrai/parallel/runtime/engine.py` (`BaseExecutor` + internal `StepSchedule`) |
| `deepspeed/runtime/zero/` | Parameter/gradient sharding, offload and precision | `astrai/parallel/runtime/dp.py` (DDP/FSDP2), `runtime/gradients.py`, `astrai/optimization/optimizer/` |
| `deepspeed/runtime/tensor_parallel/` | Tensor-parallel module sharding | `astrai/parallel/runtime/tp.py` (DTensor `parallelize_module`) |
| `deepspeed/runtime/sequence_parallel/` | Context and sequence parallelism | `astrai/parallel/runtime/cp.py` (`CPState`) and `TPConfig.sequence_parallel` |
| `deepspeed/runtime/pipe/` | Pipeline stages, 1F1B schedule and checkpoint gathering | `astrai/parallel/runtime/pipe/{stage,engine}.py` |
| `deepspeed/runtime/activation_checkpointing/` | Selective and per-stage recomputation | `ActivationCheckpointingConfig` and `runtime/parallelizer.py` |
| `deepspeed/runtime/checkpointing/` | Distributed weight and `Stateful` persistence | `astrai/serialization/checkpoint.py`, `runtime/pipe/stage.py`, `Stateful` protocol |
| `deepspeed/ops/` | Custom CUDA kernels | `astrai/extension/` and `csrc/` |

#### Initialization and parallel step flow

```mermaid
sequenceDiagram
    participant CLI as train.py
    participant Builder as TrainContextBuilder
    participant Par as runtime/parallelizer
    participant Eng as runtime/engine (BaseExecutor)
    participant Sched as StepSchedule (internal)
    participant Trainer as Trainer
    participant Strat as Strategy
    participant Opt as Optimizer / Checkpoint

    Note over CLI,Opt: Initialization and parallelization
    CLI->>Builder: build(TrainConfig, TrainRuntimeDependencies)
    Builder->>Builder: comm/topology.build_topology (dp, pp, cp, tp)
    Builder->>Par: parallelize_model(meta_model, config, topology, executor)
    Par->>Par: before_shard -> PP stage -> TP (DTensor) -> AC -> DP/FSDP2 -> materialize
    Par-->>Builder: parallelized_model, pp_boundaries
    Builder->>Eng: prepare(model) and configure_execution(topology, schedule, boundaries)
    Builder->>Opt: build optimizer, scheduler, restore Stateful checkpoint
    Builder-->>CLI: TrainContext

    Note over CLI,Opt: Training step (callers stay schedule-oblivious)
    CLI->>Trainer: train()
    loop Each training step
        Trainer->>Eng: train_step(model, strategy, batch)
        Eng->>Sched: run microbatches (GradAccum or 1F1B)
        Sched->>Strat: forward and loss (via CPState if cp > 1)
        Strat-->>Sched: microbatch loss / outputs
        Sched->>Eng: backward and accumulate gradients
        Eng-->>Trainer: reduced step metrics
        Trainer->>Opt: optimizer.step() and zero_grad()
        opt Checkpoint interval
            Trainer->>Opt: save(model, optimizer, stateful_components)
        end
    end
```

#### 4D mesh topology

`ParallelTopology` orders the 4D device mesh as `(dp, pp, cp, tp)` from
outermost to innermost so the highest-bandwidth collective (`TP`) stays on
contiguous intra-node NVLink ranks while `PP` and `DP` span nodes:

```mermaid
flowchart LR
    subgraph N0["Node 0 - PP Stage 0 (Intra-node NVLink)"]
        subgraph CP0["CP Rank 0"]
            G0["GPU 0 (tp=0)"] ---|"NVLink TP All-Reduce / All-Gather"| G1["GPU 1 (tp=1)"]
        end
        subgraph CP1["CP Rank 1"]
            G2["GPU 2 (tp=0)"] ---|"NVLink TP All-Reduce / All-Gather"| G3["GPU 3 (tp=1)"]
        end
        CP0 ---|"NVLink CP Ring / All-to-All"| CP1
    end

    subgraph N1["Node 1 - PP Stage 1 (Intra-node NVLink)"]
        subgraph CP2["CP Rank 0"]
            G4["GPU 4 (tp=0)"] ---|"NVLink TP All-Reduce / All-Gather"| G5["GPU 5 (tp=1)"]
        end
        subgraph CP3["CP Rank 1"]
            G6["GPU 6 (tp=0)"] ---|"NVLink TP All-Reduce / All-Gather"| G7["GPU 7 (tp=1)"]
        end
        CP2 ---|"NVLink CP Ring / All-to-All"| CP3
    end

    N0 <==>|"Inter-node IB / RoCE - PP P2P Activations / Grads"| N1
    DP_NOTE["DP Axis (outermost): replicates stages across node groups via FSDP2 / DDP"]
    N0 -.-> DP_NOTE
    N1 -.-> DP_NOTE
```

### Update and publication flow

```mermaid
sequenceDiagram
    participant T as Trainer
    participant S as Strategy
    participant R as RolloutRunner
    participant E as Executor
    participant B as Callbacks
    participant O as Optimizer / Scheduler
    participant H as MetricHistory
    participant C as CheckpointCallback
    opt Online training
        T->>R: Collect scored rollout
        R-->>T: Versioned result
        T->>S: Prepare rollout batch
    end
    Note over T,S: Trainer selects replay and minibatches
    T->>S: Iterate losses for one update
    T->>E: Backward and synchronize selected boundary
    T->>E: Normalize accumulated gradients
    T->>B: Dispatch pre-update hooks
    B->>E: GradientClippingCallback clips gradients
    B->>H: MetricCallback stages measurements
    T->>O: Update actor (inside rollout lock when online)
    opt Online training
        T->>R: Publish replicas, advance version and update count
    end
    T->>S: after_update (critic or old policy)
    T->>O: Clear actor gradients and advance schedule
    T->>H: Commit records and counters after success
    Note over T,C: Publish only at a checkpoint-safe boundary
    T->>C: Dispatch post-update hooks
    C->>H: Capture history snapshot
    C->>C: Write staging files and atomically publish
    C->>H: Acknowledge successful publication
```

The sequence shows one successful update reaching a publication boundary.
Online replay can contain several updates before a data window becomes safe.
If an update mutates weights and then fails, counters alone cannot repair the
model; publication remains disabled and the previous checkpoint remains valid.

`MetricHistory` belongs to the run because both measurement and persistence need
the same committed prefix. The callbacks communicate through that state, so
neither callback controls the other. Full-resume state and exported inference
weights serve different purposes; see the [checkpoint contract](../guides/training.md#checkpoint).

## Inference

The inference engine has three layers: **Frontend → Core → Runner**.
Scheduling and KV management belong to Core; workspace and graph execution
belong to Runner. Runner is implemented in the `worker/` package.

Network adapters are entrypoints around Frontend. Model/cache tensor layouts
are dependencies used by Runner, and `types.py` / `interface.py` carries shared data.
These are not additional inference-engine layers.

```mermaid
classDiagram
    direction TB
    namespace Frontend {
        class InferenceEngine
        class InputProcessor
        class OutputProcessor
        class RequestTracker
    }
    namespace Core {
        class EngineLoop
        class Scheduler
        class CacheManager
        class PolicyVersionGuard
    }
    namespace Runner {
        class GPUModelRunner
        class InferenceWorkspace
        class CUDAGraphRunner
        class PendingExecution
    }

    InferenceEngine --> InputProcessor : prepare inputs
    InferenceEngine --> OutputProcessor : decode events
    InferenceEngine *-- RequestTracker : track consumers
    InferenceEngine --> EngineLoop : submit and cancel
    EngineLoop *-- Scheduler : schedule and apply results
    EngineLoop *-- PolicyVersionGuard : serialize operations
    Scheduler *-- CacheManager : allocate and release KV
    EngineLoop *-- GPUModelRunner : execute plans
    EngineLoop --> PendingExecution : materialize results
    GPUModelRunner --> PendingExecution : return handles
    GPUModelRunner *-- InferenceWorkspace : device buffers
    GPUModelRunner *-- CUDAGraphRunner : capture and replay
    GPUModelRunner ..> CacheManager : shared cache binding
```

| Layer | Owns | Why it is separate |
| --- | --- | --- |
| Frontend | Input processing, consumer tracking, output decoding and text stops | Text APIs can change without altering scheduling; tokenized rollout can enter core directly |
| Core | Execution loop, request queues, planning, KV allocation and policy versions | Scheduling, accepted output and resource lifetime need coordinated state ownership |
| Runner | Input tensors, model execution, sampling, workspace, graphs and deferred results | Device optimizations do not decide request completion or logical KV release |

Source imports point **frontend → core → worker → model/cache layout**.
The worker does not retain mutable scheduler requests, but it still calls
`CacheManager.bind()` to turn core allocation state into device cache views.
This shared object is a remaining coupling, not eliminated by type-only imports.
The model itself consumes tensors and cache layouts without request queues.

The engine is an in-process driver. Colocated rollout shares the learner's model
and serializes generation with policy updates. Async rollout uses separate frozen
replicas; that placement is owned by the rollout backend, not the frontend.

The request path is **register → admit → plan → execute → materialize → apply
→ deliver**. Materializing a `PendingExecution` only resolves its result; the
scheduler validates identity and policy version before accepting it. A terminal
event ends consumption, but in-flight GPU work must retire before KV reuse.

The [inference architecture](inference/README.md) expands the layer diagram,
design patterns and execution sequence. [Events](inference/events.md) defines
cancellation and shutdown; [core](inference/core.md) explains allocation and
the remaining cache-binding dependency.

Global token-budget scheduling, progressive prompt-page admission and recompute
preemption remain outside the current inference implementation.

## Shared infrastructure and contracts

Model execution, tokenization, serialization and backend dispatch are shared by
the data, training and inference paths. They provide reusable operations while
their callers retain ownership of request and training progress.

### State ownership

| State | Owner | Lifetime / boundary |
| --- | --- | --- |
| Settings and component specifications | Configuration | Validated before rank-local construction |
| Model, optimizer, loaders and counters | TrainContext | One training run; counters follow committed updates |
| Pending and committed metric records | MetricHistory | Pending until update commit; retained until successful save |
| Requests and KV allocation | Scheduler | Admission through terminal state and in-flight retirement |
| Execution buffers and CUDA graphs | GPUModelRunner | Reused within an inference instance |
| Weight version and mutation lock | PolicyVersionGuard | Serializes shared-model generation, scoring and updates |
| Published checkpoint files | Checkpoint | Immutable step directory after atomic publication |

Changing a boundary should update its focused contract rather than adding an
independent state owner.

### Extension points

Use `Factory.create(name, ...)` for registered components and
`create_from_config()` when selecting constructor fields from a broad config.
Top-level training components use `ComponentSpec(type, params)`; callbacks are
passed as instances. Custom constructors accepting `**kwargs` own their validation.

Operation selection belongs to `astrai.extension`. Exact CUDA wrappers live in
`extension/kernel`; they do not choose fallback implementations. A strict
`op_backend(...)` scope raises for unsupported calls, while automatic dispatch
may choose another compatible backend.

Keep CLI parsing and examples in `scripts/`. Shared execution and validation
belong in `astrai/`. See [testing](testing.md) for the checks that guard these
boundaries.
