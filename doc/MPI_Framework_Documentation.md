# Distributed-Memory Parallel Branch-and-Bound for MINLPs Using MPI

> **Scope:** Technical documentation of the current `mbnbparmpi` implementation in Minotaur (master–worker architecture, message protocol, dynamic work donation, asynchronous incumbent synchronization, and cross-task pseudocost reuse). Structured for direct translation to LaTeX (`\section`, tables, figures, and algorithms).

---

## 1. Overview & Design Goals

`mbnbparmpi` extends Minotaur's convex MINLP branch-and-bound solver (`Bnb`) to distributed-memory clusters using MPI (`MPI_COMM_WORLD`). Instead of sharing a global search tree in memory or migrating complex C++ `Node` object graphs, the implementation uses:

1. **Full Problem Replication:** Every MPI rank reads the same AMPL `.nl` file and executes an identical presolve step so variable indices and constraint layouts match across all processes without serializing the problem instance.
2. **Master–Worker Coordinator Pattern:** Rank `0` partitions the root search space into subproblems, dispatches them dynamically using best-bound selection, tracks worker load, relays incumbents, and detects global termination. Ranks `1..N-1` solve entire subtrees locally using Minotaur's branch-and-bound machinery.
3. **Stateless Subproblem Representation:** Subproblems are encoded as flat `std::vector<double>` arrays containing the path of variable-bound changes from the root (`VarBoundMod` / `VarBoundMod2`), avoiding pointer serialization.
4. **Pull-Based Dynamic Work Donation (Optional):** When enabled (`MPI_USE_DRIVER=1`, donation on by default), idle parked workers trigger `REQ_DONATE` messages to busy workers, which donate open subtree nodes at safe points.
5. **Asynchronous Incumbent Synchronization:** Workers periodically drain incoming `UPDATE_INCUMBENT` messages and publish improvements non-blockingly through `SyncPCBProcessor` / `SyncBndProcessor`.
6. **Worker-Local Pseudocost Reuse:** Workers accumulate pseudocost statistics (`peerTU_`, `peerTD_`, `peerSU_`, `peerSD_`) across sequential tasks and feed them into `MPIReliabilityBrancher`.

**Minimum cluster size:** At least 2 MPI ranks (1 Master + 1 Worker).

```bash
mpirun -np <P> ./mbnbparmpi [minotaur-options] <instance.nl>
```

---

## 2. System Architecture & File Map

### 2.1 Deployment & Component Architecture

```mermaid
flowchart TB
    subgraph R0["Rank 0 (Master Process)"]
        M_MAIN["BnbParMPIMain / BnbParMPI"]
        M_PART["Root Partitioner\n(solveNode + pickBranchVar)"]
        M_COORD["MPILoadCoordinator"]
        M_POOL["pool_ (Open Subproblems)"]
        M_PARK["parked_ Queue + idleTime_"]
        M_OUT["outbox_ (MPI_Isend / MPI_Test)"]
        M_INC["Global Incumbent (inc_)"]
        M_MAIN --> M_PART --> M_COORD
        M_COORD --- M_POOL
        M_COORD --- M_PARK
        M_COORD --- M_OUT
        M_COORD --- M_INC
    end

    subgraph RK["Ranks 1..N-1 (Worker Processes)"]
        W_MAIN["BnbParMPIMain / BnbParMPI"]
        W_LOOP["MPIWorker"]
        W_SYNC["IncSync (MPI_Iprobe / drain / publish)"]
        W_PC["Pseudocost History\n(peerTU_, peerTD_, peerSU_, peerSD_)"]
        W_DRV["MPISubtreeSolver (MPI_USE_DRIVER=1)\nor BranchAndBound (default)"]
        W_PROC["SyncPCBProcessor / SyncBndProcessor\n+ MPIReliabilityBrancher"]
        W_MAIN --> W_LOOP
        W_LOOP --- W_SYNC
        W_LOOP --- W_PC
        W_LOOP --> W_DRV --> W_PROC
        W_PROC --- W_SYNC
        W_PROC --- W_PC
    end

    M_OUT -- "SEND_NODE / REQ_DONATE /\nUPDATE_INCUMBENT / TERMINATE" --> W_LOOP
    W_LOOP -- "REQ_WORK / RETURN_RESULT /\nDONATE / UPDATE_INCUMBENT" --> M_COORD
```

### 2.2 Source File Classification

#### Active Implementation Files

| File | Role |
|---|---|
| [BnbParMPIMain.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/solvers/BnbParMPIMain.cpp) | Entry point: `MPI_Init`, rank/size validation (`size >= 2`), option parsing, problem reading on all ranks, `MPI_Finalize`. |
| [BnbParMPI.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/solvers/BnbParMPI.h), [BnbParMPI.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/solvers/BnbParMPI.cpp) | Solver driver: identical Jacobian/Hessian & presolve setup on all ranks; master root partitioning (`runMaster_`), worker handoff (`runWorker_`), final reporting and task outcome classification. |
| [MPITag.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPITag.h) | Strongly typed `enum class MPITag` message tags and `toInt()` helper. |
| [MPISubproblem.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPISubproblem.h) | Core data structures (`BoundChange`, `Subproblem`, `Incumbent`, `SubResult`) and flat `std::vector<double>` pack/unpack helpers. |
| [MPILoadCoordinator.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPILoadCoordinator.h), [MPILoadCoordinator.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPILoadCoordinator.cpp) | Master event loop: best-bound dispatch, dispatch-time pruning, parked worker queue, `REQ_DONATE` scheduling, incumbent relay, non-blocking `outbox_`, termination detection, load-balance stats. |
| [MPIWorker.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIWorker.h), [MPIWorker.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIWorker.cpp) | Worker loop: `REQ_WORK` loop, idle message handling, local bound application/restoration, engine/handler/relaxer construction, subtree solving, pseudocost aggregation. |
| [MPISubtreeSolver.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPISubtreeSolver.h) | Custom branch-and-bound subtree driver with a C2 donation hook, `toSub_()` path extraction, and clean tree release. |
| [MPIIncSync.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIIncSync.h) | `IncSync` incumbent state and `SyncPCBProcessor` / `SyncBndProcessor` wrappers for non-blocking drain, inject, and publish. |
| [MPIReliabilityBrancher.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIReliabilityBrancher.h) | Thin subclass of `ParReliabilityBrancher` forwarding accumulated peer pseudocost counts and weighted sums plus a monotonic node counter. |

#### Scaffolding, Legacy & Test Files

| File | Status |
|---|---|
| `MPIEnvironment.h/.cpp` | Early MPI wrapper scaffold (not used by `BnbParMPIMain`). |
| `MPICommunicatorInterface.h`, `MPICommunicator.h/.cpp` | Abstract byte-buffer communicator interface (not wired into `MPILoadCoordinator`/`MPIWorker`, which call raw `MPI_*` directly). |
| `MPINodeSerializer.h/.cpp`, `MPITestSerializer.cpp` | Earlier node serialization prototype and standalone `mpi_roundtrip_test` executable. |
| `MPIWorkerResult.h` | Minimal earlier result struct superseded by `SubResult` in `MPISubproblem.h`. |
| `DistParBranchAndBound.*`, `BnbDistPar*` | Pre-existing Minotaur distributed-parallel files separate from `mbnbparmpi`. |

### 2.3 Minotaur Integration Class Hierarchy

```mermaid
classDiagram
    class Solver
    class BnbParMPI {
        -int rank_
        -int size_
        +solve(ProblemPtr p) int
        -runMaster_(ProblemPtr p)
        -runWorker_(ProblemPtr p)
    }
    class PCBProcessor
    class BndProcessor
    class SyncPCBProcessor {
        -IncSync* sync_
        +process(NodePtr, RelaxationPtr, SolutionPoolPtr)
        +foundNewSolution() bool
    }
    class SyncBndProcessor {
        -IncSync* sync_
        +process(NodePtr, RelaxationPtr, SolutionPoolPtr)
        +foundNewSolution() bool
    }
    class ParReliabilityBrancher
    class MPIReliabilityBrancher {
        -const UIntVector* ptu_, ptd_
        -const DoubleVector* psu_, psd_
        -UInt nodes_
        +findBranches(...) Branches
    }
    class Heuristic
    class IncumbentHeur {
        -vector~double~ x_
        -double v_
        +solve(NodePtr, RelaxationPtr, SolutionPoolPtr)
    }

    Solver <|-- BnbParMPI
    PCBProcessor <|-- SyncPCBProcessor
    BndProcessor <|-- SyncBndProcessor
    ParReliabilityBrancher <|-- MPIReliabilityBrancher
    Heuristic <|-- IncumbentHeur
```

---

## 3. Communication Protocol & Wire Format

### 3.1 MPI Message Tags (`MPITag.h`)

| Tag | Value | Direction | Active? | Description |
|---|---:|---|---|---|
| `REQ_WORK` | `100` | Worker → Master | Yes | Worker is idle and requests a subproblem (payload: 1 `double`, worker rank). |
| `RETURN_RESULT` | `101` | Worker → Master | Yes | Worker finished a subtree; reports bounds, status, node counts, and optional incumbent. |
| `DONATE` | `102` | Worker → Master | Yes | Reply to `REQ_DONATE` containing 0 or more donated `Subproblem`s. |
| `SEND_NODE` | `200` | Master → Worker | Yes | Dispatches one serialized `Subproblem` along with the master's current `Incumbent`. |
| `NO_WORK` | `201` | Master → Worker | No | Defined in enum; replaced by silent parking in `parked_`. |
| `REQ_DONATE` | `202` | Master → Worker | Yes | Requests open nodes from a busy worker (payload: 1 `double`, current `parked_.size()` hint). |
| `UPDATE_INCUMBENT` | `300` | Bidirectional | Yes | Worker publishes a new best solution to Master; Master relays to all other busy workers. |
| `TOKEN_PASS` | `301` | — | No | Reserved for Dijkstra–Safra termination detection; unused in current master–worker design. |
| `TERMINATE` | `302` | Master → Worker | Yes | Sent to parked workers once global termination conditions are met (payload: `0.0`). |

### 3.2 Wire Format (`MPI_DOUBLE` Flat Arrays)

All active messages are transmitted as contiguous `MPI_DOUBLE` arrays (no custom MPI derived datatypes):

| Message | Layout |
|---|---|
| `SEND_NODE` (`packTask`) | `[id, nB, (var, isUpper, value) × nB, incValue, hasInc, x[0..n-1]?]` |
| `RETURN_RESULT` (`packResult`) | `[taskId, status, lb, ub, nodes, created, engineProblems, improved, hadInc, hasSol, x[0..n-1]?]` |
| `DONATE` (`packSubproblems`) | `[count, (lb, nB, (var, isUpper, value) × nB) × count]` |
| `UPDATE_INCUMBENT` | `[value, x[0..n-1]]` |
| `REQ_WORK` | `[rank]` |
| `REQ_DONATE` | `[parkedCountHint]` |
| `TERMINATE` | `[0.0]` |

> **Note:** `MPILoadCoordinator::isend_()` uses `MPI_Isend` and keeps each message alive in `outbox_` via `std::shared_ptr<std::vector<double>>` until `MPI_Test` reports completion in `progress_()`. Before returning, `run()` calls `MPI_Wait` on all remaining outbox entries.

---

## 4. Runtime Protocol & Message Choreography

```mermaid
sequenceDiagram
    participant Wj as Worker j (Idle)
    participant M as Master (Rank 0)
    participant Wi as Worker i (Busy)

    Note over Wj,Wi: 1. Normal Work Dispatch
    Wi->>M: REQ_WORK (rank i)
    M-->>Wi: SEND_NODE (task id, bounds, inc)

    Note over Wj,Wi: 2. Dynamic Work Donation
    Wj->>M: REQ_WORK (rank j)
    Note right of M: pool_ empty → park_(j)
    M-->>Wi: REQ_DONATE (hint = parked_.size())
    Note right of Wi: Wait for safe point (!dived_)
    Wi->>M: DONATE (k subproblems, or empty)
    Note right of M: Assign IDs ≥ 1,000,000, push to pool_
    M-->>Wj: SEND_NODE (donated task, inc)

    Note over Wj,Wi: 3. Asynchronous Incumbent Sync
    Wi->>M: UPDATE_INCUMBENT (val, x)
    Note right of M: If val < inc_.value - 1e-9
    M-->>Wj: UPDATE_INCUMBENT (val, x)
    Note left of Wj: drain() + inject() before node solve

    Note over Wj,Wi: 4. Completion & Termination
    Wi->>M: RETURN_RESULT (task id, status, lb, ub, stats)
    Wi->>M: REQ_WORK (rank i)
    Wj->>M: RETURN_RESULT (...)
    Wj->>M: REQ_WORK (rank j)
    Note right of M: pool_ empty ∧ busy==0 ∧ pendingReq==0
    M-->>Wi: TERMINATE
    M-->>Wj: TERMINATE
```

---

## 5. Master Coordination & Load Balancing

### 5.1 Root Partitioning (`BnbParMPI::runMaster_`)

Before launching `MPILoadCoordinator`, Rank `0` expands the root search tree in serial using a local `Relaxation` and NLP/LP engine:
- **Target subproblems:** `target = numWorkers * MPI_TASKS_PER_WORKER` (default `2` tasks/worker).
- **Relaxation cap:** `maxRelax = 50 * target`.
- **Node selection:** Minimum `lb` (best-bound) from `open`.
- **Branching rule:** Most fractional integer/binary variable (`|x - round(x)| > 1e-6`).
- **Bound tightening/pruning:** Infeasible relaxations are skipped; nodes with `obj >= inc.value - 1e-6` are pruned; integer-feasible relaxations update `inc`.

### 5.2 Coordinator Policies (`MPILoadCoordinator`)

- **Best-bound dispatch with pruning (`takeTask_`):** Repeatedly picks the minimum-`lb` subproblem in `pool_`. Any task with `lb >= inc_.value - 1e-6` is discarded and increments `pruned_`.
- **Parking & idle-time tracking:** When `pool_` is empty upon `REQ_WORK`, the worker is appended to `parked_` and `parkedSince_[w]` is recorded via `MPI_Wtime()`. Unparking accumulates `idleTime_[w]`.
- **Donation throttling (`requestDonation_`):**
  - Disabled if `MPI_NO_DONATE` is set.
  - Maintains `countPending_() < parked_.size()` (at most one outstanding `REQ_DONATE` per parked worker) and at most one pending request per busy worker.
  - Selects a busy worker round-robin (`rr_`).
  - Newly donated subproblems receive IDs starting at `nextId_ = 1,000,000`.
- **Incumbent relay:** On `UPDATE_INCUMBENT`, if `buf[0] < inc_.value - 1e-9`, the master updates `inc_` and asynchronously relays via `isend_()` to every other **busy** worker (`w != src && busy_[w]`). Idle/parked workers receive the latest incumbent embedded in their next `SEND_NODE`.
- **Termination condition (`maybeFinish_`):** Global termination occurs if and only if:
  `pool_.empty() && countBusy_() == 0 && countPending_() == 0`.
  All parked workers are then popped and sent `TERMINATE`.

### 5.3 Worker State Machine

```mermaid
stateDiagram-v2
    [*] --> Requesting: start / send REQ_WORK
    Requesting --> IdleWait: wait MPI_Probe(0, ANY_TAG)
    IdleWait --> IdleWait: UPDATE_INCUMBENT (absorb)
    IdleWait --> IdleWait: REQ_DONATE (reply empty DONATE)
    IdleWait --> Terminated: TERMINATE
    IdleWait --> Solving: SEND_NODE (unpackTask + beginTask)

    Solving --> Solving: drain / inject / publish incumbent
    Solving --> Donating: REQ_DONATE & safe point (!dived_)
    Donating --> Solving: send DONATE, re-fetch cur

    Solving --> Reporting: subtree finished / send RETURN_RESULT
    Reporting --> Requesting: flush deferred empty DONATE if pending
    Terminated --> [*]
```

---

## 6. Worker Execution, Subtree Solver & Donation

For each received `Subproblem`, `MPIWorker::solveSubproblem_()`:

1. **Applies bounds** from `sub.bounds` to the local replicated `ProblemPtr`, saves `oldVals`, and calls `p->calculateSize()`.
2. **Builds solver stack:** LP/NLP engine via `EngineFactory`, handlers (`SOS1`, `RC`, `SOS2`, `IntVar`, `Linear`, `NlPres`), `SyncPCBProcessor` (if `handlers.size() > 1`) or `SyncBndProcessor`, `MPIReliabilityBrancher`, and `NodeIncRelaxer`.
3. **Solves subtree:**
   - **Default (`MPI_USE_DRIVER` unset):** Uses Minotaur's standard `BranchAndBound` (`shouldCreateRoot(false)`). Work donation is inactive in this mode.
   - **Custom driver (`MPI_USE_DRIVER` set):** Uses `MPISubtreeSolver`, enabling dynamic donation via `setHook(...)`.
4. **Collects `SubResult`:** Records `hadInc` (whether an incumbent existed *at task start*), `status`, `lb`, `ub`, `nodes`, `created`, parsed `engineProblems` count from `nproc->writeStats()`, and `inc` if `sync_.ownFound`.
5. **Updates pseudocost history:** Accumulates `peerSU_[i] += pu[i]*tu[i]`, `peerTU_[i] += tu[i]` (and similarly for down-branching) for subsequent tasks on the same worker.
6. **Cleans up & restores bounds** in reverse order so the local `ProblemPtr` is ready for the next task.

### 6.1 `MPISubtreeSolver` Loop & C2 Donation Hook

```mermaid
flowchart TD
    A["Pre-root heuristics\n(IncumbentHeur if knownX non-empty)"] --> B["Create & process root node\n(np_->processRootNode)"]
    B --> C{"Prunable?"}
    C -- Yes --> C1["reset / prune / removeActive"]
    C -- No --> C2["branch; decide should_dive\nselect nxt = getCandidate if !should_dive"]
    C1 --> D["cur = nxt; updateLb()"]
    C2 --> D
    D --> E{"done_(cur)?"}
    E -- Yes --> Z["Record lb_, ub_, created_\nrelease_(cur, dived_prev); delete tm_"]
    E -- No --> F["createNodeRelaxation\nSync*::process (drain → inject → solve → publish)"]
    F --> G{"nodePrunable_(cur)?"}
    G -- Yes --> G1["reset / prune / remove if !dived_prev\nnxt = getCandidate; dived_prev = false"]
    G -- No --> G2["branch; dive or getCandidate"]
    G1 --> H["cur = nxt; dived_ = dived_prev"]
    G2 --> H
    H --> I{"hook_ && cur?"}
    I -- Yes --> J["pollDonateReq_()\nIf donateReq_ && canDonate() (!dived_ && open >= 2):\ndonate(k) → sendDonation_(out)\ndirty_ = true → cur = getCandidate()"]
    I -- No --> K
    J --> K{"activeNodes >= dfsThresh_?"}
    K -- Yes --> K1["Switch TreeManager to DepthFirst"]
    K -- No --> E
    K1 --> E
```

- **Donation batch size:** `want = max(1, 2 * donateHint_)`, capped at `max(1, openNodes() / 2)`.
- **Safe-point invariant:** `canDonate()` requires `!dived_ && tm_->getActiveNodes() >= 2`. Because `tm_->getCandidate()` can prune other nodes, `donate()` sets `dirty_ = true` so `cur` is immediately re-fetched afterward.
- **Deferred empty reply:** If a `REQ_DONATE` arrives during a task that never hits a safe point, `MPIWorker::run()` sends an empty `DONATE` immediately after `RETURN_RESULT` so `pendingReq_[w]` on the master never deadlocks.
- **Path extraction (`toSub_`):** Walks from `n` up to the local root, concatenating `base_` with branching `pMods` and node `mods`. Only `VarBoundMod` and `VarBoundMod2` are currently supported; any other `Modification` causes `toSub_()` to return `false` and abort donating that node.

---

## 7. Incumbent Synchronization & Pseudocost Reuse

### 7.1 `IncSync` Lifecycle (`MPIIncSync.h`)

| Method | When Called | Action |
|---|---|---|
| `beginTask(inc, n)` | Start of worker task | Sets `nvars`, resets per-task flags/counters, absorbs master's initial incumbent if present. |
| `drain()` | Before each node solve | Loops `MPI_Iprobe` + `MPI_Recv` on `UPDATE_INCUMBENT` from Rank `0`; keeps strictly better value (`m[0] < known - 1e-9`). |
| `inject(sp)` | Before each node solve | If `known < sp->getBestSolutionValue() - 1e-9`, adds `knownX` to local `SolutionPool` and sets `injected = true`. |
| `publish(sp)` | After each node solve | If local pool improves `known` by `> 1e-9`, updates `known`/`knownX`, sets `ownFound = true`, and sends `UPDATE_INCUMBENT` to Rank `0`. |

Both `SyncPCBProcessor` and `SyncBndProcessor` override `foundNewSolution()` to return `sync_->injected || Base::foundNewSolution()`, ensuring Minotaur's `TreeManager::setUb()` updates immediately even when the incumbent arrived from a peer rather than a local solve.

### 7.2 Pseudocost Reuse (`MPIReliabilityBrancher`)

When `MPI_NO_PC_REUSE` is **not** set, `MPIWorker` passes pointers to its persistent `peerTU_`, `peerTD_`, `peerSU_`, and `peerSD_` vectors into `MPIReliabilityBrancher`. On each call to `findBranches()`, it increments a local `nodes_` counter (for the cooldown logic in `ParReliabilityBrancher`) and forwards zero-padded copies of the peer vectors to `ParReliabilityBrancher::findBranches(...)`.

---

## 8. Configuration Flags & Diagnostics

### 8.1 Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `MPI_TASKS_PER_WORKER` | `2` | Target number of root-partitioned subproblems per worker (`target = numWorkers * val`). |
| `MPI_USE_DRIVER` | unset (off) | If set, workers use `MPISubtreeSolver` instead of `BranchAndBound`, enabling dynamic work donation. |
| `MPI_NO_DONATE` | unset (on) | If set, disables `REQ_DONATE` in `MPILoadCoordinator`. |
| `MPI_NO_SYNC` | unset (on) | If set, disables `drain()`, `inject()`, and `publish()` in `IncSync` (Phase A baseline behavior). |
| `MPI_NO_PC_REUSE` | unset (on) | If set, passes empty vectors to `MPIReliabilityBrancher` (disables cross-task pseudocost reuse). |
| `MPI_DUMP_STATS` | unset (off) | Prints full `nproc->writeStats()` output per task on workers. |

### 8.2 Per-Task Outcome Classification (`BnbParMPI::classify`)

At the end of `runMaster_()`, each completed task is printed in a summary table classified by:

- `OPTIMAL (new incumbent)` — `r.improved != 0`
- `UNBOUNDED` — `r.status == SolvedUnbounded`
- `STOPPED EARLY (not exhausted)` — status is neither `SolvedOptimal` nor `SolvedInfeasible`
- `SUSPECT: no solution, engine problems=...` — `r.engineProblems > 0`
- `PRUNED BY INCUMBENT` — `r.hadInc != 0`
- `NO SOLUTION (infeasible? engine stats unavailable)` — `r.engineProblems < 0`
- `INFEASIBLE (no engine problems)` — otherwise

---

## 9. Known Limitations & Cleanup Notes

1. **Supported node modifications in donation:** `MPISubtreeSolver::addMod_()` only handles `VarBoundMod` and `VarBoundMod2`. Non-bound cuts or constraint modifications cannot be serialized in donated subproblems.
2. **Global lower bound reporting:** `BnbParMPI::runMaster_()` currently sets `lb_ = ub_` assuming exhaustive search, even if a worker terminates early due to `time_limit`, `node_limit`, or `gap_limit`.
3. **Unused enum values & abstractions:** `MPITag::NO_WORK`, `MPITag::TOKEN_PASS`, `MPICommunicator*`, `MPIEnvironment`, `MPINodeSerializer`, and `MPIWorkerResult.h` are not used by the active `mbnbparmpi` execution path.
4. **CMake duplication:** `base/MPIEnvironment.cpp` is listed twice in `MINOTAUR_SOURCES` in [src/CMakeLists.txt](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/CMakeLists.txt).
5. **Local pseudocost scope:** Pseudocost history is reused across tasks *within* a single worker rank, not exchanged across ranks via MPI.
6. **Master single-threaded bottleneck:** All `REQ_WORK`, `RETURN_RESULT`, `DONATE`, and `UPDATE_INCUMBENT` handling runs in a single serial loop on Rank `0` (mitigated for sends by `outbox_` non-blocking `MPI_Isend`).

---

## 10. Notes for LaTeX Translation

- **Sectioning:** Top-level headings map cleanly to `\section{}`, subheadings to `\subsection{}`.
- **Diagrams:**
  - *Section 2.1 (Architecture)* → TikZ block diagram (`positioning`, `fit`).
  - *Section 2.3 (Class hierarchy)* → `tikz-uml` or simple TikZ inheritance arrows.
  - *Section 4 (Sequence diagram)* → `pgf-umlsd` or `msc`.
  - *Sections 5.3 & 6.1 (State machine & flowchart)* → TikZ (`automata` / `shapes.geometric`).
- **Tables:** Sections 2.2, 3.1, 3.2, 7.1, and 8.1 translate directly to `booktabs` tables.
