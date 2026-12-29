# CLAUDE.md — BnbParMPI (distributed MPI branch-and-bound on Minotaur)

> Handoff from a planning chat. Items marked **[unverified]** were never confirmed against the code; check before relying on them.

## Goal
Build `BnbParMPI`, a distributed-memory (MPI) NLP-based branch-and-bound solver for **convex MINLPs**, on top of the Minotaur toolkit. It extends Minotaur's OpenMP solver `BnbPar` (`mbnbpar`) from one node to many processes. This is stage 1 of a thesis. Later stages are a UG-like solver-agnostic framework, topology-aware (NUMA, hierarchical) load balancing, RL for load-balancing decisions, and communication optimisation.

## Hard rules (agreed with the owner)
1. **Never edit Minotaur's core** (`src/base/*` that isn't ours, `TreeManager`, `BranchAndBound`, branchers, engines). Only add new files, or subclass and re-implement on top of the public API. We deliberately did not patch `TreeManager::clearAll()`.
   - Known exceptions, committed in `b5d793a`: `CGraph::grad_` now stops at the first error (**changes behaviour**; revert unless needed), an error print in `CNode::grad`, a missing `;` in `IpoptEngine.cpp`, a comment in `Node.h`, and per-worker brancher stats printed by `BnbPar.cpp`. `src/CMakeLists.txt` is also edited, to build our files.
2. **Convex MINLPs only** (convex, nonlinear, with integers; owner's reminder 2026-12-23). Correctness checks and all benchmark results use only this set: the 376 MINLPLib instances flagged convex, listed in `buildDev/sweep_ipopt_1223/convex_minlp.txt`. Sweeps that include nonconvex instances are only for finding crashes and hangs; don't investigate wrong answers there. On a convex instance, any objective that differs from the MINLPLib value is a real bug, ours or Minotaur's. Serial `mbnb` alone is not a safe reference, since it can be wrong too (see "Core bugs"). Mismatches on nonconvex instances are expected. Of the early smoke tests, tln4 is nonconvex; tls2 and ex1223 are convex according to MINLPLib (this file used to call tls2 nonconvex).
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
# same engine everywhere, see "Engines":
./bin/mbnb --nlp_engine ipopt --qp_engine None $NL/<inst>.nl          # serial reference
./bin/mbnbpar --nlp_engine ipopt --threads 8 $NL/<inst>.nl            # OpenMP reference
mpirun -np 5 ./bin/mbnbparmpi --nlp_engine ipopt $NL/<inst>.nl        # ours: 1 master + 4 workers
```
- Options go before the `.nl` file, for example `--tree_search bfs|dfs|BthenD` (default `bthend`), `--node_limit N`, `--nlp_engine ipopt|filter-sqp|uno`.
- Machine: 20 hardware threads. Keep `-np` at or below 11 by default. `-np 17` needs `mpirun --use-hwthread-cpus` (slots limit) and works with it.
- Status and objective check against MINLPLib and `mbnb`, with CSV: `scripts/bench_mpi.py` (see Stage F). It runs only `mbnb` and ours, not `mbnbpar`.
- Pilot benchmark, `mbnb` against ours (1 master + 7 workers) on the 8 P-cores: `scripts/bench_pilot.py run|summary` (2026-12-26). `mbnbpar` was dropped, see "Engines"; commit `fa44d92` has the version that runs it. Instances in `bench/pilot_instances.txt`. External wall time, resumable, binding checked in every run. For the plot, use `buildRelease/venv/bin/python` (has matplotlib). Selection data: `buildRelease/pilot_sel_1226/`.
- Older benchmark script: `buildDev/test.sh [inst]` (serial vs OpenMP vs MPI, takes hours; its header calls it `overnight.sh`). Results go to `buildDev/overnight_<inst>_<date>/` (the two pedigree runs are in `buildDev/pedigree_sp_top4_350tr_1215_2225/` and `..._1216_1519/`). `buildDev/` is git-ignored, so scripts and logs there are not versioned. The earlier `run_bench.sh` is no longer in the tree. All three solvers use Ipopt in it, and its serial run also has `--qp_engine None` since 2026-12-23 (step 5 runs serial with the default engine on purpose).
- **`buildDev` is a Debug build** (`-g`, no optimisation; checked 2026-12-22). All timings below come from it. Redo them in Release before using them in the thesis.
- **`buildRelease` is the Release build, for all benchmarks** (since 2026-12-24, git-ignored). It needs its own `make install` after code changes. To recreate it: `mkdir buildRelease; cd buildRelease; cmake -DCMAKE_BUILD_TYPE=Release -DTHIRD_PARTY_PATH=../third-party ..; make install -j12`. Without `THIRD_PARTY_PATH`, cmake builds only the library. On 85 small convex instances it gives the same objectives and node counts as Debug and is about 1.5 times faster.
- Stale headers: an old copy under `build/include/minotaur/` has confused IntelliSense before. Trust `make`, not the editor squiggles.
- Debug attach: the `MINOTAUR_DEBUG_RANK` spin-wait is **no longer in the code**, so re-add one to `main` if needed. Before attaching gdb, run `echo 0 | sudo tee /proc/sys/kernel/yama/ptrace_scope`. Never leave a `std::cin.get()` pause in `main`: it hangs `mpirun` and ruins timings.

### Engines (owner's rule: every solver in a comparison uses Ipopt)
- **Defaults differ:** `mbnb` and `mbnbparmpi` use filter-sqp, `mbnbpar` uses Ipopt. Always pass `--nlp_engine ipopt`.
- **Pure QPs** (quadratic objective, linear constraints; 65 of the 376 convex MINLPLib instances): serial `mbnb` solves them with bqpd, whatever `--nlp_engine` says. `--qp_engine None` makes it use the NLP engine. `mbnbpar` and ours never use the QP engine.
- **Linear after presolve:** all three solvers use the LP engine (OsiLP) and `--nlp_engine` has no effect. **pedigree_sp_top4_350tr is such a case**, so runs labelled "Ipopt" on pedigree below really solve LPs. They are fair comparisons, but not Ipopt benchmarks.
- Checked with gdb on netmod_dol2, tls2 and pedigree (2026-12-23).
- **`mbnbpar` gets no speedup on NLPs with our Ipopt (found 2026-12-26).** Ipopt 3.14.13 is built with MUMPS only and lets one thread at a time into MUMPS (`mumps_call_mutex`, seen in gdb). m6, 12 s, Release: 869 nodes with 1 thread, 879 with 8; ours 5,313 with 7 workers. MPI ranks are separate processes and don't share the lock. LP cases such as pedigree are not affected by it. **Any future comparison with `mbnbpar` or another threaded solver needs HSL** (a thread-safe linear solver; Minotaur's message names MA97), used by all solvers compared (owner, 2026-12-26). `libhsl.so` can be loaded at runtime through `ipopt.opt` (not tested); it is not installed.

### Environment switches (all read via `getenv`, pass with `mpirun -x VAR`)
| Var | Effect |
|---|---|
| `MPI_USE_DRIVER=0` | Workers use `BranchAndBound::solve()` instead of `MPISubtreeSolver`, so no donation. **Not supported for timed runs** (CPU-time limit); rank 0 prints a warning if a time limit is set. **The driver is the default since 2026-12-23**; before that it was off unless this was set. |
| `MPI_NO_DONATE=1` | Disable node donation (C3). |
| `MPI_NO_SYNC=1` | Disable mid-solve incumbent sharing (Phase B). |
| `MPI_SYNC_INTERVAL=s` | Seconds between checks for incoming incumbents (default 0.5; 0 = every node). Publishing is always immediate. With one worker the check is skipped. |
| `MPI_TASKS_PER_WORKER=k` | Master ramp-up target, k × workers (default 2; 0 = whole problem as one task). The master always solves the root itself, so 0 adds one node to the count. |
| `MPI_DONATE_MIN=N` | F8: a worker donates only with at least N open nodes (default 10). |
| `MPI_DONATE_INTERVAL=s` | F8: at most one donation per worker every s seconds (default 0.2). |
| `MPI_DONATE_BATCH=k` | F8: nodes per donation (default 16); at least 2 per parked worker, at most half of the open nodes. `2 / 0 / 1` for the three gives the old behaviour. |
| `MPI_HANG_GRACE=s` | F5: rank 0 aborts the run this many seconds after `--time_limit` if a worker doesn't answer (default 120). Must be longer than the slowest node. `bench_mpi.py` sets it from `--grace`. |
| `MPI_TIMING=1` | Each worker prints a `timing:` line at the end (setup, NLP solves, strong branching, idle, communication; `MPITiming.h`). Off by default. |
| `MPI_RAMPUP=mostfrac` | E3, ablation only: the old ramp-up, which branches on the most fractional variable. |
| `MPI_MASTER_PC=1` | E3, ablation only: send the master's pseudocosts with every task. **Off by default since 2026-12-28** (no benefit measured). Before that it was on, and `MPI_NO_MASTER_PC=1` turned it off; `bench/e3_20261228/run.py` uses the old switch. |
| `MPI_NLP_FALLBACK=0` | Turn off the second Ipopt solve after a failure (`MPIIpoptEngine`, on by default since 2026-12-28). Failures are still counted. |
| `MPI_NO_PC_REUSE=1` | E1: pass empty peer pseudocosts (also ignores the master's). |
| `MPI_PC_CAP=0` | E1: use imported counts uncapped. By default they are capped at `thresh_-1` (averages kept). Ignored with `MPI_NO_PC_REUSE`. |

## Files and classes (ours)
Locations: MPI files in `src/base/`, solver files (`BnbParMPI*`) in `src/solvers/`. Committed in `b5d793a` (2026-12-22).

| File / class | Role |
|---|---|
| `BnbParMPIMain.cpp` | `MPI_Init`, `Environment`, read options and the `.nl` file on every rank. |
| `BnbParMPI` (`Solver` subclass; `.h`/`.cpp`) | `solve()`: set the AMPL Jacobian and Hessian (`iface_` from `Solver`) and presolve **on every rank**, then `runMaster_()` (rank 0) or `runWorker_()`. Also `writeBnbMPIStatus_`. Sets `ub_`, `lb_`, `status_` from the coordinator's incumbent. |
| `MPITag.h` | `enum class MPITag`: `REQ_WORK=100`, `RETURN_RESULT=101`, `DONATE=102`, `TASK_FAILED=103`, `SEND_NODE=200`, `NO_WORK=201`, `REQ_DONATE=202`, `UPDATE_INCUMBENT=300`, `TERMINATE=302` (+ `toInt`). |
| `MPISubproblem.h` | `BoundChange{var,isUpper,value}`, `Subproblem{id,lb,bounds}`, `Incumbent{value,x}`, `SubResult`, and `pack`/`unpack` to `double` arrays (tasks, results, donation lists). |
| `MPILoadCoordinator` | Master event loop on `MPI_Probe(ANY_SOURCE)`. Owns the pool (best-bound), `busy_`, the parked workers, the incumbent, and the outbox. **All sends go through `MPIOutbox` (MPI_Isend)**; this fixed a real deadlock. |
| `MPIWorker` | `run()` loop, `solveSubproblem_()`, `pollDonateReq_()`, `sendDonation_()`, `sync_` (`IncSync`), `donateHint_`, `peer_` (E1, own pseudocosts of earlier tasks) and `masterPC_` (E3, the master's). |
| `MPIOutbox.h` | Non-blocking sends for the master and the workers (F6): keeps each buffer until its send is done (`send`, `progress`, `waitAll`; `abandon` before `MPI_Abort`). |
| `MPIIncSync.h` | `IncSync` (`absorb`, `beginTask`, `drain`, `inject`, `publish`), plus `SyncPCBProcessor` / `SyncBndProcessor`, which override `process()` to drain and publish incumbents at every node. |
| `IncumbentHeur` (in `MPIWorker.cpp`) | A `Heuristic` that adds the known incumbent to the pool before the root (via `addPreRootHeur`). |
| `MPISubtreeSolver.h` | Our copy of the `BranchAndBound::solve()` + `processRoot_` loop, with a per-node hook, `canDonate()`, `donate(k, out)`, `toSub_()` (bound path), and safe teardown. |
| `MPISubtreeSetup.h` | Engine, handlers, node processor, brancher and relaxer for one tree search, like `Bnb::getBab_()`. Used by the worker for each task and by the master's ramp-up. |
| `MPIIpoptEngine` (`.h`/`.cpp`) | Subclass of `IpoptEngine` that solves a failed NLP once more with fixed fallback options. `newNLPEngine()` creates it for the master's root solve, ramp-up and all tasks. |
| `MPIPseudocosts.h` | `Pseudocosts`: counts and weighted sums per variable (`add`, `cap`, `learnedBy(brancher)`). |
| `MPIReliabilityBrancher.h` | E1: subclass of `ParReliabilityBrancher`. Overrides the 6-arg `findBranches` and forwards to the 11-arg one with zero-padded peer arrays and a monotonic `nodes_` counter. |
| `MPINlPresHandler.h` | Subclass of `NlPresHandler` used in the workers. Overrides `simplePresolve` to subtract the objective constant from the incumbent value (see "Core bugs"). |
| `MPINodeSerializer` (+ `mpi_roundtrip_test`) | Full `Node` to bytes and back. Round-trip and Valgrind clean. **Unused** in the current flow; kept for pseudocost transfer later. |
| `MPICommunicator*`, `MPIEnvironment`, `MPIWorkerResult.h` | Early design, **unused**: nothing else includes them, though the `.cpp` files are still compiled. |

## Control flow
1. **All ranks:** read the `.nl` file, set the Jacobian and Hessian, run an identical presolve. Every rank then has the same problem, so variable indices agree and only (index, bound, value) data is ever sent.
2. **Master ramp-up (`runMaster_`, `rampUp_`; new in E3):** solve the root relaxation separately first (infeasible, unbounded, integral, or only one task wanted: no tree needed). Then run the workers' own tree loop and reliability brancher from the root, best-first, until the tasks-per-worker target is open (`MPISubtreeSolver::setRampUp`). So the root is solved twice, and both solves count as nodes.
   - The open nodes become tasks, smallest bound first and in creation order on ties. **The order on ties matters:** siblings have equal bounds, the brancher creates the preferred child first, and Minotaur's heap returns the newest first. With the wrong order, slay05m took 294 nodes instead of 62.
   - If a node fails in ramp-up, ramp-up stops and the open nodes, the failed one included, go to the workers.
   - With `MPI_MASTER_PC=1`, the master's pseudocosts go out with every task. A worker adds them to a copy of its own history, then applies the cap; they are never stored in its history, so they are not counted twice.
   - Tasks carry only branching bounds. Fixings that presolve and strong branching found at the ancestors are not sent (`bounds not sent=` in the log); same as for donations.
3. **Coordinator loop:**
   - `REQ_WORK`: send the best-bound task with the incumbent. If the pool is empty, park the worker and send `REQ_DONATE` (hint = number parked) to one busy worker.
   - `RETURN_RESULT`: record it, and adopt the solution if better.
   - `UPDATE_INCUMBENT`: keep it if better and relay it to busy workers.
   - `DONATE`: add to the pool and serve parked workers.
   - Tasks with lb ≥ incumbent are dropped at dispatch.
   - Terminate when the pool is empty, no worker is busy and no request is outstanding.
4. **Worker task:** apply the bound path with `changeBound` (saving old values), build engine, handlers, `PCBProcessor`, brancher, `NodeIncRelaxer` and `Relaxation` exactly like `Bnb::getBab_()`, inject the incumbent, solve (the driver, or `BranchAndBound` with `MPI_USE_DRIVER=0`), return the result, restore bounds in reverse order. Donated tasks get IDs from 1,000,000 up. A task that fails is sent back with `TASK_FAILED` (F7).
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

### Core bugs (Minotaur's code, not fixed; found 2026-12-23)
- **`NlPresHandler::simplePresolve`** passes the full incumbent value to `fixObjBins_` without subtracting the objective constant, so it can cut off better solutions. It can also fix binaries wrongly. Needs a negative constant.
  - Before our fix, st_test3 (convex, optimum -7) gave -6 with ours at np 2; np 3 and 5 were right. `mbnb` gets -7 there, but only by luck: with the cost of `x10` changed from -1 to -101, `mbnb` gives -105 instead of -107.
  - Reproduced in unmodified upstream master `9c1be4c`. Subtracting the constant fixes it, as `LinearHandler::simplePresolve` already does. `--nl_presolve 0` avoids it.
  - Report for the developers: `doc/bug_NlPresHandler_objective_constant.md` (written, not sent).
  - **Not caused by how we set up presolve** (checked 2026-12-23; still -6 at np 2 after aligning presolve with `mbnb`, and -7 with `--nl_presolve 0`): the presolved problem and the node handlers are the same as in `mbnb`, the core `BranchAndBound` loop gives -6 too, and `mbnb` makes the same wrong discard when given our task 2 (`x6 = 1`) with incumbent -6.
  - st_test3 is in scope: convex IQP, quadratic objective, 13 integer variables.
  - **Fixed in our workers (2026-12-24)** with the subclass `MPINlPresHandler`; the core is unchanged, so `mbnb` still has the bug.
    - st_test3 gives -7 at np 2, 3, 5 and 9, with the driver and with `BranchAndBound`.
    - Nine cost variants of st_test3 (np 2, 3, 9; default and one task; both subtree solvers): 108/108 right. The build before the fix gets 32 of them wrong.
    - 99 small convex instances (Ipopt, 5 s, Debug; `buildDev/nlpres_1224/`): np 2 gives 83 MATCH, 16 INCONCLUSIVE; np 5 gives 84 and 15; no ERROR. At np 2, the 83 instances that finished before and after have the same objective, nodes and tasks, except st_test3's objective.
- **Out of scope (owner, 2026-12-23): nemhaus, oil2, hda.** Presolve alone gives wrong answers there, in `mbnb` too. The benchmark lists them as `SOLVER_ERROR`. Use them only to test early exits and shutdown. No workaround, no bug report, no more digging.
- On two tiny hand-written infeasible problems, presolve reported "optimal" in `mbnb` and in ours. For files outside MINLPLib the benchmark can't catch this, because both agree.
- `Problem::isFeasible` segfaults on a null solution, so `mbnb` crashes on unbounded linear problems. Ours no longer reaches it (see F3).

### Root presolve and postsolve: aligned with `Bnb` (2026-12-23)
- `BnbParMPI::presolve_` now uses the same settings as `Bnb::presolve_`: no dual fixing if the `.nl` file has AMPL defined variables, and no removal of variables or constraints and no `NlPresHandler` with `--use_native_cgraph 0`. Before, ours ignored both. Settings compared with `mbnb` in gdb.
- Rank 0 now calls `getPostSol` and `writeSol_`, so `--display_solution 1` and `--write_sol_file 1` give the solution in the original variables. Before, they did nothing.
- Checked on the 99 small convex instances (Ipopt, np 2, 5 s limit): objectives and node counts are the same as before for all 85 that finish, and all 95 solutions pass `mcheck` against the original `.nl` file (integers within 1e-5).
- **`--use_native_cgraph 0` is not usable:** `mbnb` itself hangs in presolve with it (8 of 8 instances gave no result in 30 s).

## Validated so far
- **Objectives match serial everywhere:** ex1223 4.5796, tls2 5.3, tln4 8.3, pedigree_sp_top4_350tr −23003.31. No deadlocks at `-np` 2–11 after the Isend fix.
- **Phase B (tln4):** incumbent sharing cut worker nodes from about 27k to about 10.7k (summed by hand).
- **C1:** the driver reproduces `BranchAndBound` node for node. **C2:** donation is correct in bfs, dfs and BthenD. **C3:** protocol checks pass (16/16 runs).
- **C4, pedigree_sp_top4_350tr** (run with `--nlp_engine ipopt`, but solved as LPs, see "Engines"; single runs):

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
- **netmod_dol2:** splitting into many tasks blows up the work (np=3 is 761 s vs 333 s serial; np 5 and 9 time out). This is parked. **Possibly an unfair comparison:** it is a pure QP, so serial probably used bqpd (no logs of those runs found in `buildDev`). Rerun with equal engines before using these numbers or blaming the splitting.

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

**Comparison on 10 convex instances** (`buildDev/e1_1222/`: `run_cmp.sh`, `sum_cmp.py`; 1 worker, 2/4/8 tasks, default engine filter-sqp, Debug build). All 90 objectives match serial. Geomean ratios to no reuse, 95% CI over instances:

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

**Next step (owner decides):** start E3, or first make tasks hold several nodes (see F8).

**Stage F, started 2026-12-23: status, bound and RESULT line.**
- Every run ends with one line from rank 0: `RESULT instance= np= status= obj= bound= gap= nodes= tasks= ... wall=`; since 2026-12-28 also `nlp_fail= fb_tried= fb_ok= nlp_fail_sb= fb_ok_sb=` (failed NLP solves, fallbacks tried and successful, and the strong-branching part). Status is `OPTIMAL`, `INFEASIBLE`, `UNBOUNDED`, `TIME_LIMIT`, `HANG` or `ERROR`. Node and solution limits give `ERROR` (reason on stderr). `gap` is in percent, `nodes` includes the ramp-up relaxations, and `wall` counts from program start.
- `MPILoadCoordinator::status()` and `lowerBound()` account for tasks left in the pool and tasks stopped early. **Before this, stopped runs were reported as optimal with gap 0.**
- `--time_limit` is wall time from program start on rank 0. The master hands out no task after the deadline.
- **F4, deadline per task (2026-12-24).** Each task carries the seconds left (not a clock time, since clocks differ between nodes). The driver checks the wall clock after every node (`setDeadline`, `env->getWTime()`, no MPI). A stopped task returns the smallest bound of its open nodes and their number. The global bound is the minimum over the pool, the stopped tasks and the incumbent. The master prints a `Left unsolved:` line.
  - Fixed: the driver used to compare the limit with CPU time. With 5 ranks on one core and a 10 s limit it stopped at 39.7 s; now at 10.3 s. The `BranchAndBound` fallback still uses CPU time (rewritten per task).
  - `python3 buildDev/f4_1224/limits.py` (about 80 s): 11 convex instances, np 3 and 5, three tree searches, driver and `BranchAndBound`, limits 1, 2 and 8 s. 117/117 pass: no bound beyond the library optimum, no false OPTIMAL, all workers shut down. Median 0.3 s late.
  - 99 convex instances at np 2 (5 s): same objectives, nodes and tasks as before F4. Smoke 12/12, early exits 102/102.
  - **Not interrupted (accepted by the owner, no core change):** reading and presolve (about 3 s on pedigree and netmod_dol2 in Debug), and a single node. Strong branching in one netmod_dol2 node took 11 s, so an 8 s limit ended at 15.7 s. The overshoot is at most about one node; serial `mbnb` behaves the same (6 s limit, stopped at 11.2 s).
  - `limits.py --presolve` (about 45 s): limits of 0.5 and 1 s, shorter than presolve, np 2 and 9: 16/16 print TIME_LIMIT with 0 nodes and shut down all workers. A limit shorter than reading the file works too.
  - **Pedigree, 60 s limit, Release, single runs side by side** (`buildRelease/f4_1224/pedigree60/`): all TIME_LIMIT, all workers shut down, bound <= -23003.31 <= objective.

    | np | Real time (s) | Bound | Objective | Nodes |
    |---|---|---|---|---|
    | 2 | 60.4 | -24193.18 | -22815.22 | 3,001 |
    | 5 | 60.4 | -24078.31 | -22932.93 | 12,666 |
    | 9 | 60.5 | -24078.31 | -22954.91 | 31,632 |

    The bound comes from ramp-up tasks still waiting in the pool (half of them, with 2 tasks per worker). The tasks being solved had reached -23581 to -23478. So bounds and gaps of timed-out runs look worse than the search really is.
- **How the solvers measure `--time_limit`** (checked 2026-12-24):

  | Solver | Clock | Starts at | Reported wall time |
  |---|---|---|---|
  | `mbnbparmpi` | wall | program start | from program start |
  | `mbnb` | CPU | program start | from program start |
  | `mbnbpar` | wall | start of the tree search | **without reading and presolve** (6.00 s reported, 9.23 s real on pedigree) |

  `mbnb` is single-threaded, so its CPU time equals wall time when it has a core to itself. `mbnbpar` with 8 threads isn't cut short, but a script that runs it must time the process itself.
- **Benchmark rules (owner, 2026-12-24), in `bench_mpi.py`:** a run counts as solved only if it finished within the limit in wall time; otherwise its status becomes TIME_LIMIT, with a note. Late answers are still checked for correctness. Default `--bin` is `buildRelease/bin`; the script warns about other build types and stale binaries, and the CSV has a `build` column. `--grace` is 120 s (see F5).
- In ramp-up, a node whose NLP solve fails goes to a worker. It used to be dropped as infeasible.
- **Backstop:** an objective at or below -1e19 (after conversion to minimisation) is reported as `UNBOUNDED` in the RESULT line. Minotaur's own "status of branch-and-bound" line is unchanged.
- **`scripts/bench_mpi.py --np N --time-limit S inst...`** (or `--list file`) runs `mbnb` and ours and writes a CSV. Default output is `buildDev/bench_<date>/` (`results.csv` plus one log per run).
  - Both solvers get `--nlp_engine ipopt --qp_engine None`. `--nlp-engine filter-sqp` changes it for both.
  - Answers are checked against MINLPLib: `MINLPLib/minlplib_sol.txt` (values) and `MINLPLib/instancedata.csv` (convexity flag). Both are git-ignored; get them from https://www.minlplib.org (`minlplib.solu`, `instancedata.csv`). Files outside the library are compared with `mbnb`.
  - Verdicts (owner's rules, 2026-12-23; the CSV column `wrong` says `mpi`, `mbnb` or `both`):

    | Verdict | Meaning | Flagged | Exit code |
    |---|---|---|---|
    | `MATCH` | both right | no | 0 |
    | `ERROR` | only `mbnbparmpi` is wrong (our bug), or either solver crashed | yes | 1 |
    | `SOLVER_ERROR` | `mbnb` is wrong, alone or together with ours (Minotaur's bug) | yes | 0 |
    | `MISMATCH` | the two differ and the library can't say which is wrong | yes | 1 |
    | `NONCONVEX`, `UNKNOWN` | something differs, but the instance is nonconvex or has no convexity flag | no | 0 |
    | `ENGINE_ERROR` | ours gave up a task only because of engine errors in a node, which `mbnb` silently prunes. Stricter checking, not a bug; anything that contradicts the library still counts as an error | listed separately | 0 |
    | `HANG` | a run was aborted or killed (F5) | yes | 1 if ours, else 0 |
    | `INCONCLUSIVE` | time limit, nothing contradicted | no | 0 |

  - Convex instances are checked against the library at any node count. On other instances a wrong answer counts only if it came from presolve alone (0 nodes). That exception is what catches nemhaus, oil2 and hda; keep it.
  - **Tolerance rule (owner, 2026-12-26):** two objective values agree if they differ by at most max(1e-4, 1e-4 × the larger absolute value). It was 1e-5 relative before. Minotaur itself stops at gap 0 (`obj_gap_percent` 0, pruning tolerance 1e-6), but Ipopt accepts small constraint violations, so values slightly below the optimum are normal (p_ball_15b_5p_2d_m: 1.7e-4). It also hides small engine errors: the filter-sqp result on cvxnonsep_nsig20r (9.4e-5 relative) now passes. Use `--tol 1e-5` to look for those; the pilot's `results.csv` has the difference in `rel_diff`.
  - Verdict tests: `python3 buildDev/f3_1223/verdicts.py` (52 made-up cases).
  - **Ipopt sweep** (`buildDev/sweep_ipopt_1223/`, np 2, 5 s limit, Debug, `.nl` files under 12 kB): the 99 convex instances give 80 MATCH, 18 INCONCLUSIVE, 1 ERROR (st_test3, fixed 2026-12-24). It replaces the filter-sqp sweep.
- **Tested 2026-12-23** with `scripts/bench_mpi.py` (np 9, driver on, Ipopt, 5400 s limit, `--jobs 2`, Debug, single runs; `buildDev/f_1223/full/`). All 4 rows are OPTIMAL and MATCH, and node and task counts agree with the logs:

  | Instance | Objective | MPI wall (s) | MPI nodes | Tasks | `mbnb` wall (s) | `mbnb` nodes |
  |---|---|---|---|---|---|---|
  | ex1223 | 4.5796 | 0.13 | 15 | 0 | 0.11 | 9 |
  | tls2 | 5.3 | 1.75 | 593 | 37 | 4.61 | 502 |
  | tln4 | 8.3 | 30.10 | 21,838 | 685 | 181.06 | 16,262 |
  | pedigree_sp_top4_350tr | -23003.31 | 749.61 | 433,049 | 17,249 | 3199.16 | 510,447 |

  Pedigree overlapped with tln4 for the first few minutes, so don't treat its times as clean timings. With a 20 s limit (`f_1223/short/`), tln4 and pedigree correctly show TIME_LIMIT.
- np 5 time-limited runs with donation active (8 runs, limits 0.5-3 s) stopped on time without hanging.
- **F5, hang protection (2026-12-24).**
  - **Rank 0 watchdog:** the master polls (`MPI_Iprobe`) instead of blocking. If a worker still hasn't answered at `--time_limit` + 120 s, it names the worker and its task on stderr, prints `RESULT ... status=HANG` with the incumbent and a valid bound (tasks of the hung workers included), and calls `MPI_Abort` (exit code 3). The final barrier is watched the same way. No time limit means no watchdog.
  - Grace is 120 s, not 60 s, because one node can take long (owner's note after F4).
  - **Backstop in `bench_mpi.py`:** kills any run 30 s after that and records HANG. It is the only protection if rank 0 itself hangs, or if a rank hangs while reading, in presolve on rank 0, or in `MPI_Finalize`. The verdict is `HANG`; exit code 1 only if `mbnbparmpi` hung.
  - `python3 buildDev/f5_1224/hang.py` (about 80 s): 18/18 pass, no processes left. A preload library (`hang.c`) makes a rank sleep forever, so the solver has no test code. Cases: worker hangs in a task, before its first request, at shutdown or in `MPI_Finalize`; worker stopped with SIGSTOP; master hangs; two runs without a hang.
- **F6, non-blocking worker sends (2026-12-24).** Work requests, results, donations and incumbents go through the same `MPIOutbox` as the master's messages. A worker never waits for the master to receive. The outbox is progressed at every node and emptied after `TERMINATE`. Message order per rank pair is unchanged, so termination counting still holds.
  - `python3 buildDev/f6_1224/repeat.py 20 plain` (about 14 min, Release, Ipopt): ex1223, tls2, tln4, 20 runs each at np 11 and 17: 120/120 finish with the right objective, no hangs. `20 stress` (tls2, tiny MPI buffers, so sends stay pending until received): 40/40.
  - At most 2 sends were pending on a worker in these runs. No speedup was measured or claimed.
  - 87 convex instances at np 2: same objectives, nodes and tasks as F5. F3, F4 and F5 tests pass.
  - Rarely (3 of about 160 kills, with both the F5 and the F6 build) `mpirun` hangs after SIGTERM although all ranks are dead. `bench_mpi.py` then uses SIGKILL after 30 s.
- **F7, task failures (2026-12-24).**
  - A worker catches any exception in a task, restores the bounds and sends `TASK_FAILED` (id, tries, bound path) instead of a result. The master retries the task once, on whichever worker takes it, then gives it up: status `ERROR`, unless the incumbent already beats the task's bound. The other tasks are still solved, and the bound includes the failed task.
  - Also a failure: no engine, a tree search that ends in an error, and an `EngineError` in a node. Minotaur prunes such a node as infeasible, which could lose solutions silently (`checkEngine` in `MPIIncSync.h`). None of the 99 small convex instances has one with Ipopt at np 2. slay07m with `--tree_search bfs` does (np 5, about half of the runs): ours says `ERROR`, `mbnb` says `OPTIMAL`. Not seen with the default search.
  - Not caught: crashes and failed asserts kill the whole run (the script records `ERROR`). `FailedInfeas` is still treated as infeasible, as in `mbnb`.
  - `python3 buildDev/f7_1224/fail.py` (about 80 s): 26/26. The switch that fails task k is in a preload library, not in the solver. Build it with `mpicxx -std=c++17 -shared -fPIC -fno-access-control -w -IbuildRelease/include/minotaur -Isrc/base -Isrc/interfaces $(pkg-config --cflags third-party/lib/pkgconfig/ipopt.pc) -o buildDev/f7_1224/fail.so buildDev/f7_1224/fail.cpp -ldl`.
- **F8, donation granularity (2026-12-24).** Three switches (see the table above). Pedigree, w=8, Debug, 3 runs each, all -23003.31 (`buildRelease/f8_1224/`, script `run.sh`):

  | Setting (min / interval / batch) | Wall (s) | Nodes, mean | Tasks | Mean idle per worker (s) |
  |---|---|---|---|---|
  | old code (`baseline_1222`, runs 1-3) | 716-1111 | 529,155 | 10,352-30,849 | 13-88 |
  | 100 / 1 s / 16 | 758-811 | 506,120 | 5,373-8,327 | 43-78 |
  | 10 / 0.2 s / 16 (default) | 851-887 | 542,985 | 14,244-19,101 | 14-30 |

  - `100 / 1 / 16` meets the owner's test (fewer tasks, narrower range, similar nodes) but is slower on small trees (median of 3, Release, np 9): tln4 46.8 s against 21.8 s, clay0304m 11.3 against 7.6, flay04m 4.4 against 3.2.
  - The default is as fast as the old behaviour or faster there (tls2 within noise), and narrower on pedigree, but does **not** reduce the number of tasks.
  - Bigger batches give more tasks, not fewer: 93-98% of donated nodes are finished after one node. Fewer tasks without idle time would need tasks that hold several nodes.
  - **One setting for every instance** (owner, 2026-12-24): keep the default, no per-instance donation settings in the benchmark.
  - **Donating the shallowest nodes: tried and reverted (2026-12-24).** The donor picks by best bound, which is about median depth. Picking by lowest depth (ties by best bound), 3 runs each, same setting:
    - Pedigree (w=8, Debug): 745-870 s, 11,307-19,349 tasks, 516,931 nodes (mean). Donated tasks did **not** get bigger: at least 99% still finish after one node, and they hold 2-4% of all nodes.
    - tln4 and clay0304m got larger, fewer tasks (means 991 against 1576, 72 against 120); no clear change in time on the 5 small instances.
    - All objectives right. Patch and logs: `buildRelease/f8_1224/pick_shallowest.patch`, `debug_pick.txt`, `small_pick.txt`. Tasks with several nodes are left for the framework stage.
  - Caveats: 3 runs per setting; the old-code runs predate F4-F7; ranks were not pinned (P- and E-cores).
- **F exit gate passed (2026-12-26; owner's definition).** Release, Ipopt, np 2, 5 and 9, 60 s limit, ranks pinned to P-cores. `python3 buildRelease/f_gate_1226/gate.py run` (about 35 min; `check` only re-evaluates the logs).
  - 31 varied convex instances (`instances.txt`), 93 runs: 80 solved with the library's status and objective, 13 TIME_LIMIT with a valid bound (m6, m7_ar25_1, sssd12-05, fo7_2, tls4, portfol_roundlot). No ERROR, HANG, MISMATCH, ENGINE_ERROR or SOLVER_ERROR; one RESULT line each; no processes left.
  - Late by at most 0.23 s, except portfol_roundlot (up to 1.45 s): single nodes there take up to 2.5 s (`gap.c`).
  - Path tests 153/153 (np 2, 5, 9) and smoke 12/12 with Ipopt in Release (`paths.sh`, `smoke.sh` there); verdict tests 52/52.
  - Pinning: `pin.sh`, passed as `--mpirun-args "--bind-to none .../pin.sh"`. One P-core per rank; at np 9 the master shares worker 1's core (8 P-cores only).
- **Earlier sweep, all F tests (2026-12-24, final code):** `buildRelease/f_exit_1224/run.sh` (about 25 min, results in `summary.txt`). Verdicts 52/52, smoke 12/12, early exits 102/102, time limits 125/125 and 16/16, hangs 18/18, task failures 26/26, repeats at np 11 and 17: 120/120 plain and 40/40 stress.
  - 99 small convex instances at np 9 (Ipopt, 10 s, Release, `--jobs 2`, so no clean timings): 94 MATCH, 5 INCONCLUSIVE, nothing wrong, no engine errors. 36 of them donated nodes.
  - Not covered: large trees (only pedigree, in the F8 runs), node limit across ranks (still open).
- **Driver is the default, `MPI_DUMP_STATS` removed (2026-12-23).** The remaining switches are experiment controls or tuning. In logs and scripts from before this date, "default" means `BranchAndBound` without donation (e.g. `tests_1222/run_after.sh`, the E1 comparison).
- **Smoke tests 12/12 pass** (`buildDev/f_1223/smoke.sh`, a few seconds: ex1223, tls2, tln4; np 3 and 9; driver and `MPI_USE_DRIVER=0`). It checks status, objective and which solver ran.
- **F3, early finishes (2026-12-23): every path shuts down all workers and prints RESULT.** Covered: solved or infeasible in presolve; root infeasible, integral or unbounded; no integer variables; tree finished during ramp-up.
  - Bug fixed: when a worker solved an unbounded root (`MPI_TASKS_PER_WORKER=0`, or `=1` at np 2), linear problems crashed and nonlinear ones printed OPTIMAL -1.8e20. The master now always solves the root.
  - `buildDev/f3_1223/paths.sh` (about 20 s): 17 cases, np 2 and 9, three modes (default; one task; one task with `MPI_USE_DRIVER=0`), 102/102 pass. Smoke tests still 12/12. Both scripts use filter-sqp; with `--nlp_engine ipopt` all 102 and all 12 runs give the right result too (checked 2026-12-23 on scratch copies; tln4 at np 9 without donation takes 139 s).
  - Wider check: 199 instances at np 9, and 199 at np 2 with one task. No hangs caused by termination counting.
- **filter-sqp gives wrong optima on convex instances; Ipopt doesn't.** With filter-sqp, 10 cvxnonsep and portfol instances were wrong. Rerun with Ipopt for both solvers (120 s, np 2 and 9), 9 of them match the library in both solvers: cvxnonsep_nsig20r, pcon20/30/40, psig20r/30r/40r, portfol_buyin, portfol_card. So these were engine errors. **portfol_roundlot is still open:** neither solver finds a solution in 120 s.
  - cvxnonsep_nsig20r (library 80.949295), np 2: filter-sqp 80.9569, Ipopt 80.94928, each the same with our driver and with `BranchAndBound`.

## Measurements after the pilot (2026-12-27, `bench/measure_20261227/`)
Release, Ipopt, P-cores, single runs. Tables: `report.md` (from `report.py`), `extra.txt`. No solver behaviour was changed.
- **Crash fix (`e3d4ef0`):** an infeasible point with nothing to branch on (Ipopt diverged, "unbounded") now fails the task instead of crashing. Test: `scripts/mpi_tests/nocand.sh`. `fo7_ar3_1` now ends with the optimal value but unproven (1-4 tasks given up).
- **Reporting:** such runs get `ENGINE_ERROR`. `bench_pilot.py rejudge DIR` re-applies the verdict rules to saved logs. The summary has a class "optimal value found, not proven" and counts nodes `mbnb` pruned after engine errors.
- **Where 7 workers spend their time** (flay05m, procurement2mot, sssd16-07, unitcommit1): 94-97% in NLP solves (5-19% of all time is strong branching), 2-5% idle, at most 0.4% task setup, at most 0.1% communication. Throughput is 3.8-5.3 times `mbnb`.
- **Main loss: each Ipopt iteration is 1.23-1.36 times slower than in `mbnb`.** Eight copies of `mbnb` at once are 1.16-1.28 times slower too, so most of it is the machine, not our code. With one worker the time per iteration equals `mbnb`'s. Clock speed or memory: not measured.
- **Second loss: strong branching**, 12-56 times more solves per node than `mbnb`. Donated tasks do 76-81% of it but hold only 2-23% of the nodes.
- **Tree size** (netmod_dol2, slay10m, batchs201210m, squfl025-025): one worker with one task gives exactly `mbnb`'s nodes + 1. Two tasks: 1.12-1.14 times (squfl025-025 2.28). Seven workers: 2.5-14.7 times.
  - At least 79% of the 7-worker nodes are in the 14 ramp-up tasks, not in donated ones.
  - **The 14-way split alone makes the trees grow** (2026-12-28; one worker, `MPI_TASKS_PER_WORKER=14`, so no parallel search): squfl025-025 2.48 times `mbnb`'s nodes, batchs201210m 2.19, slay10m 14.7, netmod_dol2 more than 6.1 (1 h limit, still in its first task, optimal value found but not proven).
  - A late good incumbent is only part of it: on slay10m the 8 tasks that started with the optimal value still needed 21,152 nodes (4.3 times `mbnb`'s whole tree). Not separated yet: the ramp-up's most-fractional branching, and each task starting with few pseudocosts.

## E3 results (2026-12-28, `bench/e3_20261228/report.md`)
Release, Ipopt, P-cores, single runs. Nodes relative to `mbnb`:

| Instance | 14 tasks, old | 14 tasks, new ramp-up only | 14 tasks, E3 | 7 workers, old (3 runs) | 7 workers, E3 |
|---|---|---|---|---|---|
| squfl025-025 | 2.48 | 0.67 | 0.66 | 3.28-3.36 | 1.64 |
| batchs201210m | 2.19 | 1.00 | 1.02 | 2.54-2.68 | 2.43 |
| slay10m | 14.69 | 1.17 | 2.30 | 5.45-5.51 (failed tasks) | 5.58 (1 failed task) |
| netmod_dol2 | > 6.11 (time limit) | not run | > 6.12 (time limit) | 9.66-14.65 | > 22.97 (time limit) |

- **The new ramp-up did the work.** The master's pseudocosts changed little on two instances and doubled slay10m's tree (one run).
- **Goal only partly met:** within 1.5 times the 1-task tree on 2 of 4 instances, and strong branching with 7 workers did not drop in general (squfl025-025 -40%, batchs201210m +13%, slay10m +29%).
- **Ramp-up is now slow and serial:** 24 s of 118 s on batchs201210m, 142 s on netmod_dol2, and the workers wait. On batchs201210m, 11 of the 13 tasks sent had a bound above the optimal value, and one task held 944 of the 1,131 nodes in ramp-up tasks.
- Strong branching at the root can't be interrupted, so short time limits overrun more (netmod_dol2, 2 s limit: 11.7 s).
- **Ipopt can hang inside one iteration** (clay0203m, np 9, rarely). Three recorded solves hang every time in serial `mbnb` too. The F5 watchdog ends such runs. Recording and replay tool: `buildDev/e3_1228/trace.cpp`.

## Ipopt fallback (2026-12-29, `bench/fallback_mono_20261229/`: `report.md`, `regression.txt`, `freeze.txt`)
- **The build is frozen since 2026-12-29 (owner).** Don't change solver code or the fallback options without asking. Source and binary checksums are in `freeze.txt`; a copy of the binaries is in `buildRelease/frozen_20261229/`.
- **What it does:** when an NLP solve fails, `MPIIpoptEngine` solves it once more with a new Ipopt object: cold start, `mu_strategy monotone` (core: adaptive), 10,000 iterations (core: 3,000). If that works, the result replaces the failed one; if not, everything goes on as before (F7). No core changes.
  - Until 2026-12-29 it used `adaptive`, like the core. A task's first solve has no warm start, so the fallback then repeated the same solve and failed again.
  - Failures: `EngineError`, `ProvenUnbounded` ("diverging iterates"), and at nodes `EngineIterationLimit`. Strong branching uses the same path; its 25-iteration limit is not a failure.
  - **Not covered:** the core reports "restoration failed" as locally infeasible and prunes the node (as in `mbnb`); only a log line shows it (393 times on fo7_ar3_1). In the fallback solve itself, it counts as failed.
- **Results** (Release, 7 workers, 1 h; all objectives right):

  | Instance | Fallback | Failed solves (node + strong br.) | Rescued | Status | Pilot (3 runs) |
  |---|---|---|---|---|---|
  | slay10m, 3 runs | monotone | 0 + 4, 2 + 4, 2 + 4 | all | OPTIMAL (3 of 3) | 3 of 3 ERROR |
  | fo7_ar3_1 | monotone | 51 + 0 | all | OPTIMAL | 3 of 3 ERROR (rerun after the crash fix) |
  | slay10m | adaptive | 2 + 5 | 5 | ERROR, gap 7.67% | |
  | fo7_ar3_1 | adaptive | 47 + 4 | 46 | ERROR, gap 1.52% | |
  | stockcycle | monotone | 4 + 34 | all | OPTIMAL | 1 of 3 ERROR |
  | clay0205m | monotone | 0 + 1 | all | OPTIMAL | 1 of 3 ERROR |
  | stockcycle | adaptive | 10 + 19 | all | OPTIMAL | |
  | clay0205m | adaptive | 3 + 0 | all | OPTIMAL | |

- **Failures without a warm start:** monotone rescued 12 of 12, adaptive 0 of 10 (two traced slay10m runs). With a warm start, monotone rescued 94 of 94.
- The pilot used the old ramp-up, so it is not a clean comparison. Failures vary between runs.
- **Regression:** 98 of 99 small convex instances unchanged at np 2 (13 of them compared under a node limit). jit1 changed from 10 to 12 nodes: a rescued strong-branching solve.
- Tests: `scripts/mpi_tests/fallback.sh` (90 cases, about 1 min) fakes Ipopt failures. All F tests pass.

## Roadmap after E1
- **E2:** pseudocost delta exchange through the master, sent with every task and donation (count-weighted sums).
- **E3:** master ramp-up with the real reliability brancher via `MPISubtreeSolver` and C2 extraction.
- **E4:** explain `mbnbpar`'s 1.79× per-node advantage at 1 thread.
- **F (robustness):** node limit across ranks. Done: task failures (F7), donation switches (F8), non-blocking worker sends (F6), hang protection (F5), time limit with a deadline per task (F4), early-stop status, driver as default, debug switch removed, early-finish paths (F3), library check in the benchmark script. st_test3 fix.
- **G (evaluation):** 5–10 convex instances with repetitions, Release build, same engine in every solver (see "Engines"), against `mbnb`, `mbnbpar` (not in `bench_mpi.py` yet; time it from outside) and ParaSCIP (built separately with UG for study).

## Cluster (IEOR lab: atreyee + teesta)
- Never run solvers, tests or large builds on the atreyee login shell; use sbatch/srun.
- Timed runs: teesta only, `--exclusive --mem=0 --cpu-bind=cores`. mbnb and mbnbparmpi for one instance always on the same node.
- Single-node runs only for now (1 GbE, firewalld). teesta: 64 cores, 2 sockets x 32.
- Claude Code runs as mez247593 without sudo. For anything needing root (system packages, /opt/shared installs, modulefiles, firewall, Slurm config), write the exact commands for Nayan to run; don't build $HOME workarounds.
- Toolchain: system gcc/gfortran/cmake/openmpi (module load openmpi); Ipopt (MUMPS, ASL) in /opt/shared/software/ipopt; Minotaur Release in ~/…/buildCluster. No Gurobi.
- /scratch is node-local; keep binaries, results and logs in $HOME.
- Order: verify config -> build -> full test suite on teesta -> pilot + scaling curve -> full benchmark.