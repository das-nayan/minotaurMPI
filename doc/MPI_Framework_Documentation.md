# Distributed-Memory Parallel Branch-and-Bound for MINLPs Using MPI

> **Status Snapshot (2026-12-23, `v0.1`):** Stage 1 of the Minotaur MPI thesis work (`mbnbparmpi`). Tagged at `v0.1` (`f7d665e` on `master`, pushed to `origin` = `https://github.com/das-nayan/minotaurMPI.git`; `upstream` = `https://github.com/coin-or/minotaur.git` with push disabled). Includes **E1** (default-on capped cross-task pseudocost reuse, `setMinNodeDist(49)` cooldown alignment, and per-task brancher telemetry), throttled incumbent sync (`MPI_SYNC_INTERVAL`, `hasPeers` skip at `w = 1`), and the E3 `w = 8` capped-reuse baseline.
>
> **Scope:** Comprehensive technical documentation of the `mbnbparmpi` framework, runtime protocols, Minotaur integration, experimental validation (C1–C4, E1, sync throttling, E3 baseline), known limitations, and roadmap. Structured for direct translation to LaTeX (`\section`, `booktabs` tables, TikZ/`pgf-umlsd` figures, and algorithms).

---

## 1. Overview & Design Goals

`mbnbparmpi` extends Minotaur's convex MINLP branch-and-bound solver (`Bnb`) to distributed-memory clusters using MPI (`MPI_COMM_WORLD`), complementing Minotaur's shared-memory OpenMP solver (`BnbPar` / `mbnbpar`). It enforces strict design boundaries so that future extensions (pseudocost exchange, UG-style solver-agnostic coordination, topology-aware load balancing, and hybrid MPI+OpenMP) remain clean:

1. **Full Problem Replication:** Every MPI rank reads the same AMPL `.nl` file, attaches identical Jacobian/Hessian callbacks (when native CGraph is off), and executes an identical presolve step so variable indices and constraint layouts match across all processes without serializing problem objects.
2. **Master–Worker Coordinator Pattern:** Rank `0` coordinates the global search, partitions the root tree into initial subproblems, dispatches tasks best-bound first, tracks idle workers, relays incumbents, and detects termination. Rank `0` never solves subtrees during coordinator execution. Ranks `1..N-1` solve entire subtrees locally using Minotaur's B&B stack.
3. **Pure MPI First (Hybrid-Ready):** All MPI communication lives inside a single thread per rank, while `MPISubtreeSolver` remains MPI-free via a generic callback hook—preserving a clean path to hybrid MPI+OpenMP later.
4. **Stateless Subproblem Representation:** Subproblems are transmitted as flat `std::vector<double>` arrays encoding the root-to-node path of variable-bound changes (`VarBoundMod` / `VarBoundMod2`), avoiding pointer-heavy C++ `Node` graph serialization.
5. **Pull-Based Dynamic Work Donation:** With `MPI_USE_DRIVER=1` (donation enabled by default), parked idle workers trigger `REQ_DONATE` requests to busy workers, which donate open subtree nodes at safe points.
6. **Asynchronous Incumbent Synchronization:** Workers non-blockingly drain incoming `UPDATE_INCUMBENT` messages and publish improvements via `SyncPCBProcessor` / `SyncBndProcessor`.
7. **Worker-Local Pseudocost Reuse (E1):** Workers accumulate pseudocost counts and weighted sums (`peerTU_`, `peerTD_`, `peerSU_`, `peerSD_`) across sequential tasks and feed them into `MPIReliabilityBrancher`, with count capping enabled by default (`MPI_PC_CAP=0` disables capping) and aligned strong-branching cooldown (`setMinNodeDist(49)`).

> [!IMPORTANT]
> **Current problem scope:** Convex MINLPs only. Any objective mismatch against serial `mbnb` is treated as a correctness bug. Early smoke tests on nonconvex instances (`tln4`, `tls2`) verified plumbing but are not correctness proofs. All commands require at least 2 MPI ranks (`1` master + `≥ 1` worker); on the 20-thread development machine, keep `-np ≤ 11`.

```bash
mpirun -np 5 ./bin/mbnbparmpi --nlp_engine ipopt <instance.nl>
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
        M_POOL["pool_ (Best-Bound Subproblems)"]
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
        W_SYNC["IncSync (throttled drain via\nMPI_SYNC_INTERVAL / skip if w=1)"]
        W_PC["Pseudocost History (E1)\npeerTU_, peerTD_, peerSU_, peerSD_\n+ default capCounts(thresh - 1)"]
        W_DRV["MPISubtreeSolver (MPI_USE_DRIVER=1)\nor BranchAndBound (default)"]
        W_PROC["SyncPCBProcessor / SyncBndProcessor\n+ MPIReliabilityBrancher (minNodeDist=49)"]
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

| File | Location | Role |
|---|---|---|
| [BnbParMPIMain.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/solvers/BnbParMPIMain.cpp) | `src/solvers/` | Entry point: `MPI_Init`, rank/size validation (`size >= 2`), option parsing, `.nl` problem reading on every rank, `MPI_Finalize`. |
| [BnbParMPI.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/solvers/BnbParMPI.h), [BnbParMPI.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/solvers/BnbParMPI.cpp) | `src/solvers/` | `Solver` subclass: attaches AMPL Jacobian/Hessian and runs identical presolve on every rank; dispatches `runMaster_()` (root partitioning + coordinator) or `runWorker_()`; prints per-task classification table and final status. |
| [MPITag.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPITag.h) | `src/base/` | Strongly typed `enum class MPITag` message tags, `MPIWorkerStatus`, and `toInt()` cast helpers. |
| [MPISubproblem.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPISubproblem.h) | `src/base/` | Core DTOs (`BoundChange`, `Subproblem`, `Incumbent`, `SubResult`) and flat `MPI_DOUBLE` pack/unpack helpers. |
| [MPILoadCoordinator.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPILoadCoordinator.h), [MPILoadCoordinator.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPILoadCoordinator.cpp) | `src/base/` | Master event loop: best-bound dispatch, dispatch-time pruning, `parked_` queue, `REQ_DONATE` throttling, incumbent relay, non-blocking `outbox_`, termination check, and load-balancing metrics. |
| [MPIWorker.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIWorker.h), [MPIWorker.cpp](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIWorker.cpp) | `src/base/` | Worker event loop, `IncumbentHeur`, bound apply/restore, engine/handler/relaxer assembly, subtree execution, default-on `capCounts()` (`MPI_PC_CAP=0` disables), `setMinNodeDist(49)`, brancher telemetry (`statValue()`), and pseudocost accumulation. |
| [MPISubtreeSolver.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPISubtreeSolver.h) | `src/base/` | MPI-free copy of Minotaur's `BranchAndBound::solve()` + `processRoot_` loop with C2 donation hook, `canDonate()`, `donate(k, out)`, `toSub_()` path extraction, and safe `release_()` teardown. |
| [MPIIncSync.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIIncSync.h) | `src/base/` | `IncSync` persistent incumbent tracker (with `hasPeers` skip at `w = 1` and `MPI_SYNC_INTERVAL` receive throttling) plus `SyncPCBProcessor` / `SyncBndProcessor` wrappers for `drain()`, `inject()`, and `publish()`. |
| [MPIReliabilityBrancher.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIReliabilityBrancher.h) | `src/base/` | E1 subclass of `ParReliabilityBrancher` overriding the 6-arg `findBranches()` stub to forward zero-padded peer counts/weighted sums and a monotonic `nodes_` counter to the 11-arg overload. |

#### Scaffolding, Legacy & Test Files

| File | Status | Notes |
|---|---|---|
| `MPIEnvironment.h/.cpp` | Unused (compiled) | Early MPI wrapper scaffold; `MPIEnvironment.cpp` is duplicated in `src/CMakeLists.txt`. |
| `MPICommunicatorInterface.h`, `MPICommunicator.h/.cpp` | Unused (compiled) | Abstract byte-buffer communicator interface; active classes call raw `MPI_*` directly. |
| `MPINodeSerializer.h/.cpp`, `MPITestSerializer.cpp` | Test / Reserved | Full `Node`-to-bytes serializer (`mpi_roundtrip_test`). Round-trip and Valgrind clean; kept for possible future rich-state transfer. |
| `MPIWorkerResult.h` | Unused | Minimal earlier result struct superseded by `SubResult` in `MPISubproblem.h`. |
| `DistParBranchAndBound.*`, `BnbDistPar*` | Pre-existing | Earlier Minotaur distributed-parallel files, independent of `mbnbparmpi`. |

#### Repository Management & Version Control State

| Item | Current State |
|---|---|
| `origin` remote | `https://github.com/das-nayan/minotaurMPI.git` (`master` tracks `origin/master` at `f7d665e`, tag `v0.1`). |
| `upstream` remote | `https://github.com/coin-or/minotaur.git` (fetch only; push URL set to `no_push`). |
| Build note | Use `make install -j$(nproc)` in `buildDev/`; plain `make` does not refresh `buildDev/bin` or `lib`. |
| Git-ignored experiment dir | `buildDev/` (Debug build `-g`, `test.sh`, C4 logs, `e1_1222/`, `tests_1222/`, and `baseline_1222/`). |

### 2.3 Minotaur Integration Class Hierarchy

```mermaid
classDiagram
    class Solver
    class BnbParMPI {
        -int rank_
        -int size_
        -double lb_, ub_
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
| `RETURN_RESULT` | `101` | Worker → Master | Yes | Worker finished a subtree; reports bounds, status, node counts, engine problems, and optional incumbent. |
| `DONATE` | `102` | Worker → Master | Yes | Reply to `REQ_DONATE` carrying 0 or more donated `Subproblem`s. |
| `SEND_NODE` | `200` | Master → Worker | Yes | Dispatches one serialized `Subproblem` alongside the master's current `Incumbent`. |
| `NO_WORK` | `201` | Master → Worker | No | Defined in enum; replaced by silent parking in `parked_`. |
| `REQ_DONATE` | `202` | Master → Worker | Yes | Requests open nodes from a busy worker (payload: 1 `double`, current `parked_.size()` hint). |
| `UPDATE_INCUMBENT` | `300` | Bidirectional | Yes | Worker publishes a strictly improved solution to Master; Master relays to all other busy workers. |
| `TOKEN_PASS` | `301` | — | No | Reserved for Dijkstra–Safra termination detection; unnecessary while all work transits Rank `0`. |
| `TERMINATE` | `302` | Master → Worker | Yes | Sent to parked workers once global termination conditions hold (payload: `0.0`). |

### 3.2 Wire Format (`MPI_DOUBLE` Flat Arrays)

All active messages are transmitted as contiguous `MPI_DOUBLE` vectors (no custom MPI derived datatypes):

| Message | Layout |
|---|---|
| `SEND_NODE` (`packTask`) | `[id, nB, (var, isUpper, value) × nB, incValue, hasInc, x[0..n-1]?]` |
| `RETURN_RESULT` (`packResult`) | `[taskId, status, lb, ub, nodes, created, engineProblems, improved, hadInc, hasSol, x[0..n-1]?]` |
| `DONATE` (`packSubproblems`) | `[count, (lb, nB, (var, isUpper, value) × nB) × count]` |
| `UPDATE_INCUMBENT` | `[value, x[0..n-1]]` |
| `REQ_WORK` | `[rank]` |
| `REQ_DONATE` | `[parkedCountHint]` |
| `TERMINATE` | `[0.0]` |

> [!NOTE]
> `MPILoadCoordinator::isend_()` uses non-blocking `MPI_Isend`, storing each send buffer as `std::shared_ptr<std::vector<double>>` inside `outbox_` until `MPI_Test` reports completion in `progress_()`. Before exiting `run()`, Rank `0` calls `MPI_Wait` on all remaining outbox requests. This non-blocking design resolved an earlier master–worker send deadlock.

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
    Note right of Wi: Wait for safe point (!dived_ && open ≥ 2)
    Wi->>M: DONATE (k subproblems, or empty)
    Note right of M: Assign IDs ≥ 1,000,000; push to pool_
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

**Ordering guarantee:** MPI FIFO point-to-point ordering between each `(worker, master)` pair ensures `RETURN_RESULT` → (optional deferred empty `DONATE`) → `REQ_WORK` arrives at Rank `0` in exact order, making central termination counting sound without Dijkstra–Safra token passing.

---

## 5. Master Coordination & Load Balancing

### 5.1 Root Partitioning / Ramp-Up (`BnbParMPI::runMaster_`)

Before starting `MPILoadCoordinator`, Rank `0` performs a lightweight best-first expansion using raw engine NLP/LP solves over a local `Relaxation`:
- **Target subproblems:** `target = numWorkers × MPI_TASKS_PER_WORKER` (default `2` tasks/worker; setting `0` leaves the entire root problem as a single task).
- **Relaxation cap:** `maxRelax = 50 × target`.
- **Selection & branching:** Picks minimum-`lb` open node; branches on the most fractional integer/binary variable (`|x - round(x)| > 1e-6`). No reliability brancher is instantiated on Rank `0`, so the master gathers no pseudocosts.
- **Pruning & incumbents:** Infeasible relaxations are dropped; nodes with `obj >= inc.value - 1e-6` are pruned; integer-feasible relaxations update `inc`.

### 5.2 Coordinator Policies (`MPILoadCoordinator`)

- **Best-bound dispatch with pruning (`takeTask_`):** Pops the minimum-`lb` subproblem from `pool_`, discarding any task with `lb >= inc_.value - 1e-6` and incrementing `pruned_`.
- **Parking & idle-time accounting:** When `pool_` is empty upon `REQ_WORK`, the worker enters `parked_` and records `parkedSince_[w] = MPI_Wtime()`. Unparking accumulates `idleTime_[w]`.
- **Donation throttling (`requestDonation_`):**
  - Disabled when `MPI_NO_DONATE` is set.
  - Enforces `countPending_() < parked_.size()` (at most one outstanding `REQ_DONATE` per parked worker) and at most one pending request per busy worker.
  - Selects busy workers round-robin (`rr_`).
  - Assigns IDs starting at `nextId_ = 1,000,000` to donated subproblems.
- **Incumbent relay:** On `UPDATE_INCUMBENT`, if `buf[0] < inc_.value - 1e-9`, updates `inc_` and relays via `isend_()` to every other **busy** worker (`w != src && busy_[w]`). Parked workers receive the latest incumbent inside their next `SEND_NODE`.
- **Termination condition (`maybeFinish_`):** Terminates iff `pool_.empty() && countBusy_() == 0 && countPending_() == 0`, then pops every parked worker and sends `TERMINATE`.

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

For each dispatched `Subproblem`, `MPIWorker::solveSubproblem_()` executes:

1. **Apply path bounds:** Applies `sub.bounds` via `p->changeBound()`, saves `oldVals`, and calls `p->calculateSize()`.
2. **Build Minotaur stack:** Engine (`EngineFactory`), handlers (`SOS1`, `RC`, `SOS2`, `IntVar`, `Linear`, `NlPres`), `SyncPCBProcessor` (if `handlers.size() > 1`) or `SyncBndProcessor`, `MPIReliabilityBrancher`, `NodeIncRelaxer`, and `Relaxation`.
   - Sets `thresh = clamp((ints + bins) / 10, 2, 4)`, `maxDepth = min(ints + bins / 20 + 2, 10)`, `setMinNodeDist(49)`, and `setIterLim(5)` for `filter-sqp`.
3. **Prepare imported pseudocosts (E1):** Copies `peerTU_/peerTD_/peerSU_/peerSD_` into task-local vectors (`impTU`, `impTD`, `impSU`, `impSD`) that outlive the solve (since the brancher retains raw pointers). Leaves them empty if `MPI_NO_PC_REUSE` is set; caps counts at `thresh - 1` via `capCounts()` **by default** unless `MPI_PC_CAP=0`. Counts `impReliable` (variables starting with both imported counts `≥ thresh`).
4. **Solve subtree:**
   - **Default (`MPI_USE_DRIVER` unset):** Minotaur's `BranchAndBound` (`shouldCreateRoot(false)`). Donation is inactive.
   - **Driver mode (`MPI_USE_DRIVER` set):** `MPISubtreeSolver`, enabling dynamic donation through `setHook(...)`.
5. **Collect result & telemetry:** Records `hadInc` (incumbent presence *at task start*), `status`, `lb`, `ub`, `nodes`, `created`, parsed `engineProblems`, `inc` if `sync_.ownFound`, and logs per-task brancher telemetry (`calls`, `strBrCalls`, `strTime`, `importedReliable`).
6. **Merge local pseudocosts:** Reads local-only counts/averages from `br->getTimesUp()/getPCUp()` (and down) and accumulates weighted sums into `peerSU_/peerTU_/peerSD_/peerTD_`.
7. **Cleanup & restore bounds:** Frees handlers/engine/relaxer/processor/driver and restores `oldVals` in reverse order so the local `ProblemPtr` returns cleanly to its post-presolve state.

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

- **Donation batch size:** `want = max(1, 2 × donateHint_)`, capped at `max(1, openNodes() / 2)`.
- **Safe-point invariant:** `canDonate()` requires `!dived_ && tm_->getActiveNodes() >= 2`. Because `TreeManager::getCandidate()` can prune dominated nodes as a side effect, `donate()` sets `dirty_ = true` so `cur` is immediately re-fetched afterward.
- **Deferred empty reply:** If `REQ_DONATE` arrives during a task that never hits a safe point, `MPIWorker::run()` emits an empty `DONATE` immediately after `RETURN_RESULT` so `pendingReq_[w]` on Rank `0` never deadlocks.
- **Path extraction (`toSub_`):** Walks from `n` up to the local root, concatenating `base_` with each ancestor's `Branch::pMods` and node `mods`. Supports `VarBoundMod` (1 bound change) and `VarBoundMod2` (2 bound changes); any other `Modification` aborts donating that node.

---

## 7. Incumbent Synchronization & Pseudocost Reuse (E1)

### 7.1 `IncSync` Lifecycle (`MPIIncSync.h`)

| Method | Trigger | Action |
|---|---|---|
| `beginTask(inc, n)` | Start of task | Records `nvars`, resets per-task flags/counters, absorbs master's dispatched incumbent if present. |
| `drain()` | Before each node solve | Returns immediately if `!enabled \|\| !hasPeers` (`size <= 2`, single worker). Otherwise, if `interval > 0` (default `0.5` s via `MPI_SYNC_INTERVAL`), checks `MPI_Wtime() - lastCheck >= interval` before looping `MPI_Iprobe` + `MPI_Recv` on `UPDATE_INCUMBENT` from Rank `0`; keeps strictly better value (`m[0] < known - 1e-9`). |
| `inject(sp)` | Before each node solve | If `known < sp->getBestSolutionValue() - 1e-9`, adds `knownX` to local `SolutionPool` and sets `injected = true`. |
| `publish(sp)` | After each node solve | **Never throttled.** If local pool improves `known` by `> 1e-9`, updates `known`/`knownX`, sets `ownFound = true`, and sends `UPDATE_INCUMBENT` to Rank `0` immediately. |

Both `SyncPCBProcessor` and `SyncBndProcessor` override `foundNewSolution()` to return `sync_->injected || Base::foundNewSolution()`, ensuring `TreeManager::setUb()` updates immediately even for peer-discovered incumbents.

### 7.2 E1 Pseudocost Reuse & Capping Pipeline

```mermaid
flowchart LR
    PREV["Earlier tasks on\nthis worker rank"] --> PEER["peerTU_, peerTD_\npeerSU_, peerSD_\n(counts & weighted sums)"]
    PEER --> SW{"MPI_NO_PC_REUSE?"}
    SW -- Set --> EMPTY["Empty vectors\n(cold start)"]
    SW -- Unset --> CAPSW{"MPI_PC_CAP == 0?"}
    CAPSW -- Yes --> IMP["Task-local copies\nimpTU, impTD, impSU, impSD"]
    CAPSW -- "No (default)" --> CAP["capCounts(thresh - 1)\nscale sum by cap / cnt\n(keeps avg; forces ≥ 1 local obs)"] --> IMP
    EMPTY --> BR["MPIReliabilityBrancher\nsetMinNodeDist(49)"]
    IMP --> BR
    BR --> PAR["ParReliabilityBrancher::findBranches\n(11-arg overload: weighted merge\n& monotonic nodes_ counter)"]
    PAR --> POST["End of task:\npeerS += p_local * t_local\npeerT += t_local"]
    POST --> PEER
```

**Why `setMinNodeDist(49)` matters:** `ParReliabilityBrancher` records `lastStrBranched_ = nodesProc + 1` while `ReliabilityBrancher` records `calls`, making `ParReliabilityBrancher`'s default strong-branching cooldown one node longer. Calling `br->setMinNodeDist(49)` restores exact parity with `ReliabilityBrancher`'s 50-node cooldown (see Section 9.3).

**Why `capCounts()` preserves averages:** For any variable with `cnt[i] > cap`, it executes `sum[i] *= (double)cap / cnt[i]; cnt[i] = cap;`, keeping the historical mean pseudocost intact while capping confidence at `thresh - 1` so every variable still requires at least one local observation in each direction before becoming reliable.

---

## 8. Configuration Flags & Diagnostics

### 8.1 Environment Variables

Pass via `mpirun -x VAR=VAL`:

| Variable | Default | Effect |
|---|---|---|
| `MPI_TASKS_PER_WORKER` | `2` | Master ramp-up target (`target = numWorkers × val`; `0` sends entire problem as 1 task). |
| `MPI_USE_DRIVER` | unset (off) | Uses `MPISubtreeSolver` instead of `BranchAndBound`, enabling dynamic work donation. |
| `MPI_NO_DONATE` | unset (on) | Disables `REQ_DONATE` scheduling in `MPILoadCoordinator`. |
| `MPI_NO_SYNC` | unset (on) | Disables `drain()`, `inject()`, and `publish()` in `IncSync` (Phase A behavior). |
| `MPI_SYNC_INTERVAL` | `0.5` | Seconds between `MPI_Iprobe` receive checks in `IncSync::drain()` (`0` = every node; invalid values warn and fall back to `0.5` s). `publish()` is never throttled; skipped entirely when `size <= 2` (1 worker). |
| `MPI_NO_PC_REUSE` | unset (on) | Passes empty peer vectors to `MPIReliabilityBrancher` (no cross-task reuse). |
| `MPI_PC_CAP` | unset (capped) | Default is **on** (caps imported pseudocost counts at `thresh - 1`, averages preserved); set `MPI_PC_CAP=0` for uncapped counts. Ignored when `MPI_NO_PC_REUSE` is set. |
| `MPI_DUMP_STATS` | unset (off) | Prints full `nproc->writeStats()` output per task on workers. |

### 8.2 Per-Task Outcome Classification (`BnbParMPI::classify`)

At the end of `runMaster_()`, each completed task is classified as:

- `OPTIMAL (new incumbent)` — `r.improved != 0`
- `UNBOUNDED` — `r.status == SolvedUnbounded`
- `STOPPED EARLY (not exhausted)` — status is neither `SolvedOptimal` nor `SolvedInfeasible`
- `SUSPECT: no solution, engine problems=...` — `r.engineProblems > 0`
- `PRUNED BY INCUMBENT` — `r.hadInc != 0`
- `NO SOLUTION (infeasible? engine stats unavailable)` — `r.engineProblems < 0`
- `INFEASIBLE (no engine problems)` — otherwise

---

## 9. Experimental Validation & Current State

> [!WARNING]
> **Debug build caveat:** `buildDev/` is currently configured with `CMAKE_BUILD_TYPE=Debug` (`-g`, no optimization). Node counts, objectives, and protocol behaviors are valid, but **all wall-clock times must be re-run in `Release` (`-O3 -DNDEBUG`)** before publication. All runs were performed on a single **12th Gen Intel Core i7-12700** (12 cores / 20 hardware threads, 1 NUMA node, 25 MiB L3 cache).

### 9.1 Early Correctness & Protocol Milestones (Phases A–C3)

- **Objective parity with serial `mbnb`:** `ex1223` (`4.5796`), `tls2` (`5.3`, smoke test), `tln4` (`8.3`, smoke test), `pedigree_sp_top4_350tr` (`-23003.31`). No deadlocks at `-np` `2–11` after switching master sends to `MPI_Isend`.
- **Phase B (incumbent sync on `tln4`):** Reduced worker node count from ~`27k` to ~`10.7k`.
- **C1 (driver parity):** `MPISubtreeSolver` reproduces `BranchAndBound` node for node.
- **C2 (donation correctness):** Verified across `bfs`, `dfs`, and `BthenD` tree search modes.
- **C3 (protocol checks):** 16/16 runs passed cleanly.
- **Parked instance (`netmod_dol2`):** Root splitting inflated total work (`np=3`: `761 s` vs `333 s` serial; `np=5, 9` timed out). Parked for later analysis.

### 9.2 C4 Scaling Study — `pedigree_sp_top4_350tr` (All Ipopt, `1216_1519`)

Source: `buildDev/pedigree_sp_top4_350tr_1216_1519/results.csv` and `summary.txt` (all runs matched optimal objective `-23003.3100`).

| Solver | Workers | Donation | Wall (s) | Speedup vs Serial | Nodes | Donations | Max Idle (s) |
|---|---:|---|---:|---:|---:|---:|---:|
| `serial` (`Ipopt`) | 1 | — | 3173.62 | 1.00× | 510,447 | — | — |
| `serial_default` (`filterSQP`) | 1 | — | 3259.14 | 0.97× | 510,447 | — | — |
| `omp` | 1 | — | 1768.87 | 1.79× | 570,435 | — | — |
| `omp` | 2 | — | 1712.74 | 1.85× | 611,283 | — | — |
| `omp` | 4 | — | 1266.11 | 2.51× | 792,605 | — | — |
| `omp` | 8 | — | 334.94 | 9.48× | 269,463 | — | — |
| `omp` | 10 | — | 326.47 | 9.72× | 265,135 | — | — |
| `mpi` | 1 | on | 4389.77 | 0.72× | 697,169 | 0 | 0.00 |
| `mpi` | 2 | on | 2116.78 | 1.50× | 584,805 | 1,555 | 35.20 |
| `mpi` | 4 | on | 1322.66 | 2.40× | 643,826 | 754 | 10.08 |
| `mpi` | 8 | on | 1012.71 | 3.13× | 653,871 | 3,226 | 39.68 |
| `mpi` | 10 | on | 1030.34 | 3.08× | 686,984 | 4,024 | 60.73 |
| `mpi` | 2 | off | 2000.07 | 1.59× | 567,760 | 0 | 117.14 |
| `mpi` | 4 | off | 1569.78 | 2.02× | 650,475 | 0 | 515.90 |
| `mpi` | 8 | off | 1079.27 | 2.94× | 667,309 | 0 | 491.25 |
| `mpi` | 10 | off | 1226.79 | 2.59× | 693,298 | 0 | 702.75 |

```mermaid
xychart-beta
    title "pedigree_sp_top4_350tr Wall Time (s) — Ipopt (Debug build)"
    x-axis [1w, 2w, 4w, 8w, 10w]
    y-axis "Wall Time (s)" 0 --> 4600
    line [4389.77, 2116.78, 1322.66, 1012.71, 1030.34]
    line [4389.77, 2000.07, 1569.78, 1079.27, 1226.79]
    line [1768.87, 1712.74, 1266.11, 334.94, 326.47]
```
*Lines top-to-bottom at 8w–10w: MPI donation ON (1012.71 s at 8w), MPI donation OFF (1079.27 s at 8w; uses the 1w baseline 4389.77 s since 0 donations occur at `w=1`), OpenMP `mbnbpar` (334.94 s at 8w).*

```mermaid
xychart-beta
    title "MPI Max Worker Idle Time (s) — Donation ON vs OFF"
    x-axis [2w, 4w, 8w, 10w]
    y-axis "Max Idle (s)" 0 --> 750
    bar [117.14, 515.90, 491.25, 702.75]
    bar [35.20, 10.08, 39.68, 60.73]
```
*First bar per pair: donation OFF (`117.14–702.75 s`). Second bar: donation ON (`10.08–60.73 s`).*

**Key C4 findings:**
- **Load balance fixed by donation:** Max idle time dropped from `491.25–702.75 s` down to `39.68–60.73 s` at 8–10 workers.
- **Strong MPI internal scaling:** `4389.77 / 1012.71 = 4.33×` at 8 workers.
- **Why OpenMP (`9.48×` vs serial) outpaced MPI (`3.13×`):** Factorizing OpenMP's speedup gives `1.79×` single-thread algorithmic advantage (`3173.62 / 1768.87`) × `5.28×` parallel scaling (`1768.87 / 334.94`). At 8 threads, OpenMP's shared `parrel` pseudocosts shrank the search tree to `269,463` nodes vs MPI's `653,871` nodes (no cross-rank pseudocost sharing yet).
- **Experimental noise & earlier run note:** The earlier `1215_2225` sweep mixed `filterSQP` (serial/MPI) with `Ipopt` (OpenMP) and showed substantial run-to-run node variance (e.g., `omp 4`: `458,703` vs `792,605` nodes; `omp 8`: `339,680` vs `269,463` nodes). Single-run ratios should be treated as directional.

### 9.3 E1 — `pedigree` Root-Cause Diagnosis & `setMinNodeDist(49)` Fix

| Run (`w = 1`, identical 2 tasks) | Task 1 Nodes | Task 2 Nodes | Total Nodes | Wall (s) | Notes |
|---|---:|---:|---:|---:|---|
| Old `ReliabilityBrancher` (`1216_1519`) | 540,288 | 156,881 | 697,169 | 4389.77 | Baseline (`MPI_USE_DRIVER=1`, `ipopt`) |
| `MPIReliabilityBrancher`, no reuse (`mpi_w1_no_reuse.log`) | 881,697 | 156,881 | 1,038,578 | 6555.15 | +49% total (cooldown off-by-one) |
| `MPIReliabilityBrancher`, reuse (`mpi_w1_reuse.log`) | 881,697 | 256,641 | 1,138,338 | 7238.07 | Task 2 +64% (single noisy run) |
| `MPIReliabilityBrancher` + **`setMinNodeDist(49)`**, no reuse (`pedigree_w1_noreuse_fix49.log`) | **540,288** | **156,881** | **697,169** | 5750.89 | Exact Task 1 & 2 node parity (`Task 1`: `calls=270664`, `strBrCalls=1218`, `strTime=3.60`, `published=52`) |

The +49% node regression after swapping to `MPIReliabilityBrancher` was completely isolated to Task 1 and traced to the 1-node cooldown mismatch in `ParReliabilityBrancher`. Adding `br->setMinNodeDist(49)` reproduced the old `ReliabilityBrancher`'s exact **540,288 / 156,881** (`697,169` total) node counts in `pedigree_w1_noreuse_fix49.log`.

### 9.4 E1 — 10-Instance Cross-Task Pseudocost Comparison (`buildDev/e1_1222/cmp/`)

Setup: 10 convex MINLPLib instances (all with MINLPLib reference solutions) × 3 task splits (`MPI_TASKS_PER_WORKER` ∈ `{2, 4, 8}`) × 3 modes (`none`, `reuse`, `cap`) = **90 runs**, single worker (`-np 2`), `setMinNodeDist(49)` enabled, `timeout 1200 s`. Script: `buildDev/e1_1222/run_cmp.sh`; aggregator: `buildDev/e1_1222/sum_cmp.py`.

**Integrity:** `90/90` completed with `rc=0`, zero objective mismatches against serial or MINLPLib, and identical Task 1 node counts across all 3 modes.

#### Aggregate Geometric-Mean Ratios (vs `none`, with 95% CI over instances)

| Metric | Mode | Geomean Ratio | 95% CI | Better / Worse / Tie (of 30) | Without `clay0304m` (95% CI) |
|---|---|---:|---|---:|---|
| Total nodes (`n`) | `reuse` | `0.904` | `[0.725, 1.127]` | 15 / 8 / 7 | `0.995` `[0.951, 1.041]` |
| Total nodes (`n`) | `cap` | `0.879` | `[0.711, 1.086]` | 19 / 4 / 7 | `0.964` `[0.928, 1.001]` |
| Later-task nodes (`later`) | `reuse` | `0.821` | `[0.403, 1.672]` | 17 / 9 / 4 | — |
| Later-task nodes (`later`) | `cap` | `0.738` | `[0.412, 1.322]` | 20 / 5 / 5 | — |
| Strong branching (`sb`) | `reuse` | **`0.519`** | **`[0.413, 0.653]`** | 26 / 0 / 4 | — |
| Strong branching (`sb`) | `cap` | **`0.836`** | **`[0.752, 0.930]`** | 21 / 0 / 9 | — |
| Total work (`nodes + strBr`) | `reuse` | `0.852` | `[0.692, 1.048]` | 22 / 3 / 5 | **`0.932`** **`[0.886, 0.980]`** |
| Total work (`nodes + strBr`) | `cap` | `0.869` | `[0.708, 1.068]` | 20 / 4 / 6 | **`0.950`** **`[0.909, 0.994]`** |
| Wall time (`w`, Debug) | `reuse` | `0.868` | `[0.675, 1.116]` | 17 / 13 / 0 | — |
| Wall time (`w`, Debug) | `cap` | `0.877` | `[0.697, 1.102]` | 16 / 14 / 0 | — |

#### Per-Instance Geometric-Mean Ratios (averaged over splits `2, 4, 8`)

| Instance | `n / reuse` | `n / cap` | `work / reuse` | `work / cap` | Notes |
|---|---:|---:|---:|---:|---|
| `batchs121208m` | 1.000 | 1.000 | 1.000 | 1.000 | At `t=2`, Task 2 pruned at root (`nodes=1, calls=0`) |
| `clay0205m` | 0.931 | 0.896 | 0.907 | 0.892 | Consistent improvement |
| `clay0304m` | **0.381** | **0.382** | **0.380** | **0.389** | Outlier gain; at `t=2`, Task 2 fell from `13,421` (`none`) to `301` (`reuse`, `importedReliable=33`) / `617` (`cap`, `importedReliable=0`) |
| `cvxnonsep_normcon40` | 1.060 | 0.994 | 0.871 | 0.988 | Slight node increase offset by fewer `strBr` solves |
| `flay05m` | 0.968 | 1.004 | 0.962 | 1.000 | Near-neutral |
| `m7_ar2_1` | 0.934 | 0.905 | 0.923 | 0.899 | Improved at `t=4, 8` |
| `p_ball_20b_5p_2d_m` | 1.074 | 1.030 | 1.056 | 1.028 | Slight regression |
| `rsyn0820m` | 0.995 | 0.978 | 0.860 | 0.955 | Work savings from fewer `strBr` solves |
| `slay10m` | 1.070 | 0.949 | 0.904 | 0.876 | `cap` outperforms uncapped `reuse` |
| `sssd25-04` | 0.938 | 0.927 | 0.922 | 0.927 | Consistent improvement |

```mermaid
xychart-beta
    title "E1 Per-Instance Total Work Ratio (nodes + strBr vs none; < 1.0 is better)"
    x-axis [batchs, clay0205, clay0304, cvxnon, flay05, m7_ar2, p_ball, rsyn08, slay10, sssd25]
    y-axis "Ratio vs none" 0 --> 1.15
    bar [1.000, 0.907, 0.380, 0.871, 0.962, 0.923, 1.056, 0.860, 0.904, 0.922]
    bar [1.000, 0.892, 0.389, 0.988, 1.000, 0.899, 1.028, 0.955, 0.876, 0.927]
```
*First bar per instance: `reuse` (uncapped). Second bar: `cap` (counts clamped to `thresh - 1`).*

**E1 takeaway:** Across the 10-instance suite, both `reuse` and `cap` cut strong-branching calls decisively (`0.519×` and `0.836×`, zero regressions across 30 configurations) and reduce total work (`nodes + strBr`) even after excluding the `clay0304m` outlier (`0.932×` and `0.950×`, both 95% CIs `< 1.0`). Raw node counts alone are nearly neutral without `clay0304m` (`0.995×` for `reuse`, `0.964×` for `cap`), and `cap` offers a lower worst-case node variance (`19` better / `4` worse vs `15` / `8`). Capped reuse (`MPI_PC_CAP` default-on) is therefore the default as of 2026-12-22. Release-build runs with repetitions are needed before finalizing wall-time claims.

### 9.5 Post-Throttle Verification & E3 Baseline (`tests_1222/` & `baseline_1222/`)

After adding `hasPeers` and `MPI_SYNC_INTERVAL=0.5` in [MPIIncSync.h](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/base/MPIIncSync.h) and making capped reuse the default (`2026-12-22`, Ipopt, driver on, Debug build):

- **Smoke tests (`buildDev/tests_1222/summary.txt`):** **12/12 PASS** (`ex1223`, `tls2`, `tln4`; `-np 3` and `-np 9`; driver on and default).
- **Single-worker sync overhead eliminated (`baseline_1222/w1_single.log`):** `w = 1`, single task, sync ON gave `3243.26 s` / `510,447` nodes / `1,124` strBr (matching sync OFF `3253 s` and serial `3173.62 s`), because `drain()` is skipped when `size <= 2`.
- **`w = 8` comparison (`tests_1222/` & `baseline_1222/`, all optimal `-23003.3100`):**

| Run | Wall (s) | Nodes | Tasks | Strong-Branching Solves | Max Idle (s) |
|---|---:|---:|---:|---:|---:|
| `w = 8`, no reuse (`tests_1222/pedigree_w8_noreuse.log`) | 991.47 | 703,778 | — | 158,602 | 22.76 |
| `w = 8`, capped reuse run 0 (`tests_1222/pedigree_w8_cap.log`) | 694.32 | 510,587 | 9,402 | 18,492 | 13.98 |
| `w = 8`, capped reuse run 1 (`baseline_1222/w8_cap_1.log`) | 1110.79 | 533,036 | 30,849 | 419,004 | 106.55 |
| `w = 8`, capped reuse run 2 (`baseline_1222/w8_cap_2.log`) | 859.60 | 562,748 | 12,329 | 109,488 | 26.61 |
| `w = 8`, capped reuse run 3 (`baseline_1222/w8_cap_3.log`) | 715.63 | 491,680 | 10,352 | 38,532 | 20.52 |
| *Mean of runs 1–3 (SD)* | *895 (200)* | *529,155 (35,700)* | — | — | — |

**Key finding — tiny-task donation flood:** All four capped-reuse runs reduced node counts (`491k–563k`) below every no-reuse run (`654k–704k`). However, wall time showed wide spread (`694–1111 s`) because donation floods the pool with tiny tasks (~99% have `≤ 20` nodes, median `1`), causing sharp spikes in strong-branching solves (`18.5k–419k`) and idle time (`14–107 s`).

---

## 10. Known Limitations, Core Edits & Roadmap

### 10.1 Technical Limitations

1. **Supported node modifications in donation:** `MPISubtreeSolver::addMod_()` handles only `VarBoundMod` and `VarBoundMod2`. Non-bound cuts or constraint modifications prevent donating that node.
2. **Global lower bound & capped-run status:** `BnbParMPI::runMaster_()` sets `lb_ = ub_` and reports `SolvedOptimal` whenever an incumbent exists, assuming exhaustive search—unreliable if any worker hits `time_limit`, `node_limit`, or `gap_limit`.
3. **Worker-local pseudocost scope:** E1 transfers pseudocosts only sequentially within one worker rank; cross-rank sharing awaits E2.
4. **Master single-threaded coordinator:** All `REQ_WORK`, `RETURN_RESULT`, `DONATE`, and `UPDATE_INCUMBENT` handling executes serially on Rank `0` (mitigated on sends via non-blocking `outbox_`).
5. **Debug build & unused files:** `buildDev/` is `-g` Debug; `base/MPIEnvironment.cpp` is listed twice in [src/CMakeLists.txt](file:///home/nayan/Desktop/minotaurMPI/minotaur/src/CMakeLists.txt); `MPITag::NO_WORK`, `MPITag::TOKEN_PASS`, `MPICommunicator*`, `MPIEnvironment`, `MPINodeSerializer`, and `MPIWorkerResult.h` are unused in the active `mbnbparmpi` flow.

### 10.2 Exceptions to the "No Core Edits" Rule (Committed in `b5d793a`)

| File | Change | Risk / Action |
|---|---|---|
| `src/CMakeLists.txt` | Adds MPI linkage, `mbnbparmpi`, `mpi_roundtrip_test` | Needed; remove duplicate `base/MPIEnvironment.cpp` entry. |
| `src/base/CGraph.cpp` | `CGraph::grad_` breaks on first `*error != 0` | **Changes behavior**; revert unless intentionally required. |
| `src/base/CNode.cpp` | Diagnostic `std::cerr` on `OpSqrt` div-by-zero | Logging only; clean up when finalized. |
| `src/base/Node.h` | Comment whitespace edit | Benign. |
| `src/interfaces/IpoptEngine.cpp` | Added missing `;` in `#else` branch | Bug fix. |
| `src/solvers/BnbPar.cpp` | Prints per-worker brancher stats | Diagnostic only for OpenMP comparisons. |

### 10.3 Milestone Status & Roadmap

```mermaid
flowchart LR
    P1["Phase A / B\nBasic Master-Worker\n+ IncSync (Done)"]
    P2["C1 - C3\nDriver, Donation,\nProtocol 16/16 (Done)"]
    P3["C4\npedigree Scaling\n4.33x MPI (Done)"]
    P4["E1 (Done)\nCapped PC Reuse,\nfix49 + 90-run Eval"]
    P4B["Sync Throttle +\nE3 Baseline (v0.1)"]
    P5["E2\nCross-Rank PC Delta\nExchange via Master"]
    P6["E3\nMaster Ramp-Up w/\nReliabilityBrancher"]
    P7["E4\nExplain mbnbpar\n1.79x 1-Thread Gap"]
    P8["F\nRobustness: Non-block\nWorker, Limits, Status"]
    P9["G\nRelease-Build Eval\nvs mbnb/omp/ParaSCIP"]

    P1 --> P2 --> P3 --> P4 --> P4B --> P5 --> P6 --> P7 --> P8 --> P9
```

**Immediate next actions:**
1. Decide whether to suppress tiny donations (median `1` node, ~99% `≤ 20` nodes) before starting **E3**, since they dominate `w = 8` wall-time and strong-branching variance.
2. Advance to **E2** (pseudocost delta exchange through Rank `0`, sent with every task/donation as count-weighted sums) and **E3** (master ramp-up with `ReliabilityBrancher` via `MPISubtreeSolver`).
3. Longer-term thesis milestones after **G**: UG-like solver-agnostic abstraction, topology-aware (NUMA/hierarchical) load balancing, RL-guided load-balancing decisions, communication optimization, and hybrid MPI+OpenMP.

---

## 11. Notes for LaTeX Translation

- **Section mapping:** Top-level `#`/`##` map cleanly to `\section{}`, `###` to `\subsection{}`.
- **Figures (Mermaid → LaTeX):**
  - *Section 2.1 (Architecture)* & *7.2 (E1 Pipeline)* & *10.3 (Roadmap)* → TikZ block/pipeline diagrams (`positioning`, `fit`, `arrows.meta`).
  - *Section 2.3 (Class hierarchy)* → `tikz-uml` or TikZ UML arrows.
  - *Section 4 (Sequence diagram)* → `pgf-umlsd` or `msc`.
  - *Sections 5.3 & 6.1 (State machine & flowchart)* → TikZ (`automata`, `shapes.geometric`).
  - *Sections 9.2 & 9.4 (Charts)* → `pgfplots` using the exact CSV / summary numbers reported in the tables.
- **Tables:** Sections 2.2, 3.1, 3.2, 7.1, 8.1, 9.2, 9.3, 9.4, and 10.2 translate directly to `booktabs` tables (`\toprule`, `\midrule`, `\bottomrule`).
