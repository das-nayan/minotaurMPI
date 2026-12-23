# CLAUDE.md — BnbParMPI (distributed MPI branch-and-bound on Minotaur)

> Handoff from a planning chat. Items marked **[unverified]** were never confirmed against the code; check before relying on them.

## Goal
Build `BnbParMPI`, a distributed-memory (MPI) NLP-based branch-and-bound solver for **convex MINLPs**, on top of the Minotaur toolkit. It extends Minotaur's OpenMP solver `BnbPar` (`mbnbpar`) from one node to many processes. This is stage 1 of a thesis. Later stages are a UG-like solver-agnostic framework, topology-aware (NUMA, hierarchical) load balancing, RL for load-balancing decisions, and communication optimisation.

## Hard rules (agreed with the owner)
1. **Never edit Minotaur's core** (`src/base/*` that isn't ours, `TreeManager`, `BranchAndBound`, branchers, engines). Only add new files, or subclass and re-implement on top of the public API. We deliberately did not patch `TreeManager::clearAll()`.
   - Known exceptions, committed in `b5d793a`: `CGraph::grad_` now stops at the first error (**changes behaviour**; revert unless needed), an error print in `CNode::grad`, a missing `;` in `IpoptEngine.cpp`, a comment in `Node.h`, and per-worker brancher stats printed by `BnbPar.cpp`. `src/CMakeLists.txt` is also edited, to build our files.
2. **Convex MINLPs only for now.** Any objective mismatch with serial `mbnb` is a real bug. tln4 and tls2 are nonconvex. They served as early smoke tests and are not proof of correctness.
3. **Master-worker topology.** Rank 0 coordinates and never solves subtrees. Ranks 1..N are workers.
4. **Pure MPI first.** Hybrid MPI+OpenMP comes only after E2 and multi-node access. Keep all MPI calls in one thread per rank and keep the subtree solver MPI-free, so hybrid stays possible later.
5. Use `#pragma once`. Use `MPITag` enums, never raw integer tags.
6. Go one step at a time and validate each step (the owner explicitly asked not to run ahead).

## Paths and commands (as used)
```bash
ROOT=~/Desktop/minotaurMPI/minotaur
cd $ROOT/buildDev
make install -j$(nproc)    # plain `make` does NOT update buildDev/bin or lib, so ./bin/* would stay old
# debug build:
cmake -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-g3 -O0" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON .
NL=$ROOT/MINLPLib/minlplib_nl/minlplib/nl
./bin/mbnb $NL/ex1223.nl                       # serial reference
./bin/mbnbpar --threads 8 $NL/<inst>.nl        # OpenMP reference
mpirun -np 5 ./bin/mbnbparmpi $NL/<inst>.nl    # ours: 1 master + 4 workers
```
- Options go before the `.nl` file, for example `--tree_search bfs|dfs|BthenD` (default `bthend`), `--node_limit N`, `--nlp_engine ipopt` (default engine is filter-sqp).
- Machine: 20 hardware threads. Keep `-np` at or below 11. `-np 17` failed to start (probably a slots limit; use `--use-hwthread-cpus` if needed).
- Benchmark script: `buildDev/test.sh [inst]` (serial vs OpenMP vs MPI, takes hours; its header calls it `overnight.sh`). Results go to `buildDev/overnight_<inst>_<date>/` (the two pedigree runs are in `buildDev/pedigree_sp_top4_350tr_1215_2225/` and `..._1216_1519/`). `buildDev/` is git-ignored, so scripts and logs there are not versioned. The earlier `run_bench.sh` is no longer in the tree.
- **`buildDev` is a Debug build** (`-g`, no optimisation; checked 2026-12-22). All timings below come from it. Redo them in Release before using them in the thesis.
- Stale headers: an old copy under `build/include/minotaur/` has confused IntelliSense before. Trust `make`, not the editor squiggles.
- Debug attach: the `MINOTAUR_DEBUG_RANK` spin-wait is **no longer in the code**, so re-add one to `main` if needed. Before attaching gdb, run `echo 0 | sudo tee /proc/sys/kernel/yama/ptrace_scope`. Never leave a `std::cin.get()` pause in `main`: it hangs `mpirun` and ruins timings.

### Environment switches (all read via `getenv`, pass with `mpirun -x VAR`)
| Var | Effect |
|---|---|
| `MPI_USE_DRIVER=1` | Workers use `MPISubtreeSolver` instead of `BranchAndBound::solve()`. Needed for donation. |
| `MPI_NO_DONATE=1` | Disable node donation (C3). |
| `MPI_NO_SYNC=1` | Disable mid-solve incumbent sharing (Phase B). |
| `MPI_SYNC_INTERVAL=s` | Seconds between checks for incoming incumbents (default 0.5; 0 = every node). Publishing is always immediate. With one worker the check is skipped. |
| `MPI_TASKS_PER_WORKER=k` | Master ramp-up target, k × workers (default 2; 0 = whole problem as one task). |
| `MPI_NO_PC_REUSE=1` | E1: pass empty peer pseudocosts. |
| `MPI_PC_CAP=0` | E1: use imported counts uncapped. By default they are capped at `thresh_-1` (averages kept). Ignored with `MPI_NO_PC_REUSE`. |
| `MPI_DUMP_STATS=1` | Print node-processor stats after each task (not brancher stats). |

## Files and classes (ours)
Locations: MPI files in `src/base/`, solver files (`BnbParMPI*`) in `src/solvers/`. Committed in `b5d793a` (2026-12-22).

| File / class | Role |
|---|---|
| `BnbParMPIMain.cpp` | `MPI_Init`, `Environment`, read options and the `.nl` file on every rank. |
| `BnbParMPI` (`Solver` subclass; `.h`/`.cpp`) | `solve()`: set the AMPL Jacobian and Hessian (`iface_` from `Solver`) and presolve **on every rank**, then `runMaster_()` (rank 0) or `runWorker_()`. Also `writeBnbMPIStatus_`. Sets `ub_`, `lb_`, `status_` from the coordinator's incumbent. |
| `MPITag.h` | `enum class MPITag`: `REQ_WORK=100`, `RETURN_RESULT=101`, `DONATE=102`, `SEND_NODE=200`, `NO_WORK=201`, `REQ_DONATE=202`, `UPDATE_INCUMBENT=300`, `TERMINATE=302` (+ `toInt`). |
| `MPISubproblem.h` | `BoundChange{var,isUpper,value}`, `Subproblem{id,lb,bounds}`, `Incumbent{value,x}`, `SubResult`, and `pack`/`unpack` to `double` arrays (tasks, results, donation lists). |
| `MPILoadCoordinator` | Master event loop on `MPI_Probe(ANY_SOURCE)`. Owns the pool (best-bound), `busy_`, the parked workers, the incumbent, and the outbox. **All sends go through `isend_` + `progress_` (MPI_Isend)**; this fixed a real deadlock. |
| `MPIWorker` | `run()` loop, `solveSubproblem_()`, `pollDonateReq_()`, `sendDonation_()`, `sync_` (`IncSync`), `donateHint_`, and the E1 members `peerTU_, peerTD_` (`UIntVector`, counts) and `peerSU_, peerSD_` (`DoubleVector`, weighted sums). |
| `MPIIncSync.h` | `IncSync` (`absorb`, `beginTask`, `drain`, `inject`, `publish`), plus `SyncPCBProcessor` / `SyncBndProcessor`, which override `process()` to drain and publish incumbents at every node. |
| `IncumbentHeur` (in `MPIWorker.cpp`) | A `Heuristic` that adds the known incumbent to the pool before the root (via `addPreRootHeur`). |
| `MPISubtreeSolver.h` | Our copy of the `BranchAndBound::solve()` + `processRoot_` loop, with a per-node hook, `canDonate()`, `donate(k, out)`, `toSub_()` (bound path), and safe teardown. |
| `MPIReliabilityBrancher.h` | E1: subclass of `ParReliabilityBrancher`. Overrides the 6-arg `findBranches` and forwards to the 11-arg one with zero-padded peer arrays and a monotonic `nodes_` counter. |
| `MPINodeSerializer` (+ `mpi_roundtrip_test`) | Full `Node` to bytes and back. Round-trip and Valgrind clean. **Unused** in the current flow; kept for pseudocost transfer later. |
| `MPICommunicator*`, `MPIEnvironment`, `MPIWorkerResult.h` | Early design, **unused**: nothing else includes them, though the `.cpp` files are still compiled. |

## Control flow
1. **All ranks:** read the `.nl` file, set the Jacobian and Hessian, run an identical presolve. Every rank then has the same problem, so variable indices agree and only (index, bound, value) data is ever sent.
2. **Master ramp-up (`runMaster_`):** best-first over raw engine NLP solves. Branch on the most fractional integer variable, prune, record incumbents, and stop at the tasks-per-worker target. No real brancher is used, so the master has no pseudocosts.
3. **Coordinator loop:**
   - `REQ_WORK`: send the best-bound task with the incumbent. If the pool is empty, park the worker and send `REQ_DONATE` (hint = number parked) to one busy worker.
   - `RETURN_RESULT`: record it, and adopt the solution if better.
   - `UPDATE_INCUMBENT`: keep it if better and relay it to busy workers.
   - `DONATE`: add to the pool and serve parked workers.
   - Tasks with lb ≥ incumbent are dropped at dispatch.
   - Terminate when the pool is empty, no worker is busy and no request is outstanding.
4. **Worker task:** apply the bound path with `changeBound` (saving old values), build engine, handlers, `PCBProcessor`, brancher, `NodeIncRelaxer` and `Relaxation` exactly like `Bnb::getBab_()`, inject the incumbent, solve (`BranchAndBound` or the driver), return the result, restore bounds in reverse order. Donated tasks get IDs from 1,000,000 up.
5. **MPI ordering per rank pair** guarantees `RESULT` → `DONATE` → `REQ_WORK`, which the termination counting relies on. No Dijkstra–Safra is needed while all work goes through the master.

## Minotaur facts learned the hard way
- `NodePtr`, `ProblemPtr` and similar are **raw-pointer typedefs**. Ownership is manual.
- Set the Jacobian and Hessian before `new Relaxation(p, env)`, or Ipopt segfaults in `eval_jac_g`. A manually built relaxation also needs `setProblem(p)`.
- `BranchAndBound` cannot be reused per node, and you can't `insertRoot()` before `solve()`: `insertRoot` asserts an empty tree, and `processRoot_` inserts its own root.
- `TreeManager`:
  - `removeActiveNode()` ignores its argument and just pops the top.
  - `pruneNode` (= `removeNodeAndUp_`) is the only call that frees nodes.
  - `getCandidate()` prunes dominated tops and resets `aNode_`.
  - `aNode_` is set only by `branch()` when diving.
  - `size_` only grows (it means "nodes created").
- Donation is safe only right after `getCandidate()` with no dive outstanding and ≥ 2 open nodes. Teardown: prune any dive node, call `getCandidate()` once, then drain the store before deleting the `TreeManager`.
- Branching bounds live on `node->getBranch()->pMods`, not on the node's own mods. The bound path = task base bounds + the branch mods of each ancestor (`VarBoundMod` → 1 change, `VarBoundMod2` → 2; any other type → don't donate).
- `shouldPrune_` sets `NodeHitUb` as a side effect and prunes within `etol_` of the UB.
- `ParReliabilityBrancher`:
  - The 6-arg `findBranches` is an empty stub, hence our subclass.
  - The members `pseudo*_` are running **averages**, `times*_` are counts, and only `updateAfterSolve` / strong branching update them.
  - `initialize()` zeroes them on the first call, so don't use `setPC*()`.
  - `findCandidates_` merges the passed arrays as **weighted sums**: `count = passed + local; avg = (passed_sum + local_avg*local_cnt)/count`. Reliability uses the combined counts.
  - No OpenMP in the brancher itself.
  - Its strong-branching cooldown is one node longer than in `ReliabilityBrancher`: it stores `lastStrBranched_ = nodesProc + 1`, the old one stores `calls`. `setMinNodeDist(49)` makes them match.
- `ReliabilityBrancher` keeps its pseudocosts private, with no accessors.

## Validated so far
- **Objectives match serial everywhere:** ex1223 4.5796, tls2 5.3, tln4 8.3, pedigree_sp_top4_350tr −23003.31. No deadlocks at `-np` 2–11 after the Isend fix.
- **Phase B (tln4):** incumbent sharing cut worker nodes from about 27k to about 10.7k (summed by hand).
- **C1:** the driver reproduces `BranchAndBound` node for node. **C2:** donation is correct in bfs, dfs and BthenD. **C3:** protocol checks pass (16/16 runs).
- **C4, pedigree_sp_top4_350tr** (Ipopt, single runs):

  | Run | Wall (s) | Nodes |
  |---|---|---|
  | serial | 3174 | 510,447 |
  | MPI, 1 worker | 4390 | 697,169 |
  | MPI, 8 workers, donation on | 1013 | 653,871 |
  | OpenMP, 1 thread | 1769 | 570,435 |
  | OpenMP, 8 threads | 335 | 269,463 |

  - Donation cut max idle time from 491–703 s to 10–61 s.
  - OpenMP's 9.5× = engine 1.03 × single-thread algorithm 1.79 × parallel 5.28. MPI's own parallel scaling is 4.33×.
  - The gap to OpenMP is extra nodes: MPI doesn't share pseudocosts, so its tree doesn't shrink. OpenMP's shared `parrel` pseudocosts halve the tree (E0 finding).
- **Node counts are noisy on pedigree.** A one-node change in the brancher's cooldown moved one task by 63%. OpenMP runs also vary between repeats (4 threads: 458,703 and 792,605; 8 threads: 339,680 and 269,463). Don't draw conclusions from single runs, including the ratios above.
- **netmod_dol2:** splitting into many tasks blows up the work (np=3 is 761 s vs 333 s serial; np 5 and 9 time out). This is parked.

## Current state (2026-12-22): E1 implemented, benefit of reuse small
E1 = carry pseudocosts across a worker's tasks with `MPIReliabilityBrancher`, merging `peerSU_[i] += pu[i]*tu[i]; peerTU_[i] += tu[i]` after each task (getters return local data only).

Results on pedigree, w=1, same two tasks in every run:

| Run | Task 1 nodes | Task 2 nodes | Total | Wall |
|---|---|---|---|---|
| old `ReliabilityBrancher` | 540,288 | 156,881 | 697,169 | 4390 s |
| new brancher, no reuse | 881,697 | 156,881 | 1,038,578 | 6555 s |
| new brancher, reuse | 881,697 | 256,641 | 1,138,338 | 7238 s |

- **The +49% from the swap is not a real regression.** It is all in task 1 and comes from the cooldown off-by-one (see `ParReliabilityBrancher` above). In 50 s runs of scratch builds, the new brancher with `setMinNodeDist(49)` found the same first 9 incumbents as the old brancher. The fix is in `MPIWorker.cpp`, and a full pedigree run without reuse gave exactly 540,288 / 156,881.
- **Driver and engine are not the cause.** The old run used `MPI_USE_DRIVER=1 --nlp_engine ipopt` and the E1 runs used neither, but switching either left the first 6 incumbents unchanged (75 s runs).
- **Reuse made task 2 worse (+64%), but this may be noise** (one instance, one run). Untested hypothesis: imported counts mark variables reliable, so strong branching stops in a different region of the tree.
- Checked in the code: `setThresh`, `setMaxDepth` and `setIterLim` are called on the new brancher, and `PCBProcessor` calls `brancher_->updateAfterSolve`.

**Comparison on 10 convex instances** (`buildDev/e1_1222/`: `run_cmp.sh`, `sum_cmp.py`; 1 worker, 2/4/8 tasks, default engine, Debug build). All 90 objectives match serial. Geomean ratios to no reuse, 95% CI over instances:

| | Reuse | Capped reuse |
|---|---|---|
| Nodes | 0.90 (0.73-1.13) | 0.88 (0.71-1.09) |
| Nodes, without clay0304m | 0.995 (0.95-1.04) | 0.96 (0.93-1.00) |
| Nodes + strong-branching solves, without clay0304m | 0.93 (0.89-0.98) | 0.95 (0.91-0.99) |
| Strong-branching solves | 0.52 (0.41-0.65) | 0.84 (0.75-0.93) |

- clay0304m (ratio 0.38 in both modes) drives the average. The reliable effect is less strong branching, not a smaller tree.
- Reuse vs capped reuse: no clear winner. Capped reuse is the default since 2026-12-22 (evening).
- Only one worker's own history was tested, not sharing between workers.
- Each task now prints a `brancher:` line (`calls`, `strBrCalls`, `strTime`, `importedReliable`).
- Pedigree with the fix was run only without reuse. The reuse rows above predate the fix.

**Pedigree after the sync throttle** (2026-12-22, Ipopt, driver on, Debug, single runs; logs `buildDev/sync_w*.log`, `buildDev/tests_1222/`). All objectives -23003.31:

| Run | Wall (s) | Nodes | Nodes/s | Strong-branching solves | Max idle (s) |
|---|---|---|---|---|---|
| w=1, single task, no reuse (overlapped with the w=8 plain reuse run for ~17 min) | 3673 | 510,447 | 139 | 1,124 | 0 |
| w=8, plain reuse (overlapped with w=1) | 1006 | 554,180 | 551 | 17,858 | 83 |
| w=8, no reuse, alone | 991 | 703,778 | 710 | 158,602 | 23 |
| w=8, capped reuse, alone | 694 | 510,587 | 735 | 18,492 | 14 |

- No-reuse w=8 with donation before the throttle: 1013 s / 653,871 and 1050 s / 679,777 (about 645 nodes/s).
- **w=1 confirmed:** rerun alone gave 3243 s / 510,447 nodes with sync on (sync off: 3253 s), so the sync overhead is gone at w=1, where the receive check is skipped rather than throttled.
- Smoke tests (ex1223, tls2, tln4; np 3 and 9; driver on and off): 12/12 pass.

**E3 baseline: pedigree w=8, capped reuse** (`buildDev/baseline_1222/`, run alone; run 0 is the capped run in the table above):

| Run | Wall (s) | Nodes | Tasks | Strong-branching solves | Max idle (s) |
|---|---|---|---|---|---|
| 0 | 694 | 510,587 | 9,402 | 18,492 | 14 |
| 1 | 1111 | 533,036 | 30,849 | 419,004 | 107 |
| 2 | 860 | 562,748 | 12,329 | 109,488 | 27 |
| 3 | 716 | 491,680 | 10,352 | 38,532 | 21 |
| Mean of runs 1-3 (SD) | 895 (200) | 529,155 (35,700) | | | |

- Nodes: all four capped runs (492k-563k) are below all three no-reuse runs (654k-704k). Wall time is **not** clearly better: the no-reuse run (991 s) is inside the capped range.
- **Donation floods the pool with tiny tasks:** about 99% of tasks have <= 20 nodes and the median is 1. The slow runs have more tasks, more strong branching (mostly in these tiny tasks) and more idle time. Likely cause of the wall-time spread, not yet proven by a fix.
- Compare E3 on nodes first; wall time needs several repeats until the tiny tasks are fixed.

**Next step (owner decides):** limit tiny donations before E3, or start E3 now.

**Known limitation until F:** `runMaster_` always sets `lb_ = ub_` and reports optimal if there is an incumbent, even if a worker stopped at a time or node limit. Don't trust the status of capped runs.

## Roadmap after E1
- **E2:** pseudocost delta exchange through the master, sent with every task and donation (count-weighted sums).
- **E3:** master ramp-up with the real reliability brancher via `MPISubtreeSolver` and C2 extraction.
- **E4:** explain `mbnbpar`'s 1.79× per-node advantage at 1 thread.
- **F (robustness):** non-blocking worker sends, time and node limits across ranks, correct early-stop status, remove debug switches, make the driver the default.
- **G (evaluation):** 5–10 convex instances with repetitions, against `mbnb`, `mbnbpar` and ParaSCIP (built separately with UG for study).
