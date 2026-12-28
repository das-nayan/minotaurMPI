# Status of mbnbparmpi: pilot benchmark and crash fix (27 December 2026)

This is a handoff from Claude Code, which ran the experiments. You don't have access to the code or logs, so everything you need is below.

## Background

- **Project:** thesis, stage 1. `mbnbparmpi` is a distributed-memory (MPI) NLP-based branch-and-bound solver for convex MINLPs, built on the Minotaur toolkit.
- **Design:** rank 0 is the master: it creates the first tasks, holds the task pool and never solves subtrees. The other ranks are workers. When the pool is empty, busy workers donate open nodes. Incumbents are shared; pseudocosts are reused within one worker, but not shared between workers.
- **Baseline:** `mbnb`, Minotaur's serial branch-and-bound.
- **Rule:** Minotaur's core code is not edited. Fixes go into our own files or subclasses.
- Minotaur's OpenMP solver `mbnbpar` is not in this benchmark. Our Ipopt uses MUMPS, which lets only one thread in at a time, so `mbnbpar` gets no speedup on NLPs. A fair comparison needs a thread-safe linear solver such as HSL MA97.

## Pilot setup

- 20 convex MINLPLib instances (6 easy, 9 medium, 5 hard), plus `pedigree_sp_top4_350tr` as a reference outside all averages.
- Intel i7-12700, 8 performance cores. `mbnbparmpi` uses 8 ranks (1 master + 7 workers), one per core; `mbnb` uses one core. Release build, Ipopt with MUMPS.
- Limit 3600 s wall time. 1 run of `mbnb` and 3 of `mbnbparmpi` per instance; the median counts. A run not solved to proven optimality counts as 3600 s.
- "Solved" means most runs finished in time with the MINLPLib value (tolerance 1e-4 relative, at least 1e-4 absolute).

## Pilot results

| | mbnb | mbnbparmpi | ratio |
|---|---|---|---|
| Instances solved (of 20) | 18 | 17 | |
| Shifted geometric mean (shift 10 s), all 20 | 247.7 s | 123.9 s | 2.0 |
| All, without clay0304m | 244.9 s | 139.1 s | 1.8 |
| Solved by both (16) | 173.3 s | 54.3 s | 3.2 |
| Solved by both, without clay0304m | 166.7 s | 60.2 s | 2.8 |

Per instance. Node ratio = our nodes / mbnb's nodes. Throughput = our nodes per second / mbnb's.

| instance | class | mbnb (s) | ours, median (s) | ours, min-max (s) | our runs solved | speedup | node ratio | throughput |
|---|---|---|---|---|---|---|---|---|
| smallinvDAXr3b200-220 | easy | 5.9 | 2.8 | 2.7-3.1 | 3/3 | 2.14 | 2.00 | 4.3 |
| enpro56pb | easy | 10.3 | 3.6 | 3.5-3.7 | 3/3 | 2.88 | 1.10 | 3.2 |
| portfol_classical050_1 | easy | 10.8 | 4.8 | 4.4-5.0 | 3/3 | 2.23 | 0.89 | 2.1 |
| syn30m03m | easy | 15.7 | 8.2 | 6.9-8.8 | 3/3 | 1.90 | 0.47 | 0.9 |
| squfl025-025 | easy | 22.2 | 19.6 | 19.0-19.6 | 3/3 | 1.14 | 3.32 | 3.8 |
| slay10m | easy | 57.6 | ERROR after about 86 s | - | 0/3 | - | about 5.5 | 3.7 |
| batchs201210m | medium | 98.3 | 103.9 | 98.6-107.8 | 3/3 | 0.95 | 2.63 | 2.4 |
| p_ball_10b_5p_3d_m | medium | 111.7 | 4.4 | 4.3-4.4 | 3/3 | 25.5 | 0.08 | 2.1 |
| clay0205m | medium | 169.8 | 36.5 | 34.7-36.5, one ERROR | 2/3 | 4.65 | 0.68 | 3.2 |
| stockcycle | medium | 253.4 | 107.8 | 93.2-107.8, one ERROR | 2/3 | 2.35 | 1.57 | 3.6 |
| clay0304m | medium | 307.3 | 7.3 | 7.1-7.8 | 3/3 | 41.9 | 0.09 | 3.6 |
| flay05m | medium | 312.5 | 98.5 | 94.0-100.7 | 3/3 | 3.17 | 1.38 | 4.4 |
| procurement2mot | medium | 392.9 | 175.2 | 164.0-190.1 | 3/3 | 2.24 | 1.61 | 3.6 |
| m6 | medium | 547.9 | 35.3 | 32.2-36.3 | 3/3 | 15.5 | 0.25 | 4.0 |
| netmod_dol2 | medium | 1158.2 | timeout | 2388, two timeouts | 1/3 | - | 10-15 | 4.7 |
| unitcommit1 | hard | 3254.1 | 1827.9 | 1810-1894 | 3/3 | 1.78 | 2.42 | 4.3 |
| sssd16-07 | hard | 2756.7 | 585.7 | 580-831 | 3/3 | 4.71 | 1.15 | 5.4 |
| rsyn0805m02m | hard | 2247.4 | 386.3 | 216-423 | 3/3 | 5.82 | 0.54 | 3.5 |
| tls4 | hard | timeout | 845.9 | 818-887 | 3/3 | at least 4.3 | - | 4.4 |
| fo7_ar3_1 | hard | timeout | crash after 811-1104 s | - | 0/3 | - | - | - |
| *pedigree_sp_top4_350tr (reference, LP)* | | 2631.6 | 650.8 | 647-660 | 3/3 | 4.04 | 0.90 | 3.7 |

What stands out:

- **The largest speedups come from smaller trees, not from parallel work alone:** clay0304m, p_ball_10b_5p_3d_m and m6.
- **The weakest results mostly come from larger trees:** netmod_dol2, slay10m, squfl025-025, batchs201210m and unitcommit1.
- **Throughput with 7 workers** is 0.9 to 5.4 times mbnb's, geometric mean 3.3 over 19 instances (without fo7_ar3_1 and pedigree). So even with equal trees, the speedup would be well below 7. The cause has not been investigated.
- **Large spread between repetitions:** netmod_dol2 (solved once in three), rsyn0805m02m (24,100 to 46,630 nodes), sssd16-07 (387,000 to 575,000 nodes).
- **Ipopt errors:** five runs (slay10m 3, clay0205m 1, stockcycle 1) found the library objective, but Ipopt failed twice on some task, so they end as ERROR. `mbnb` silently prunes a node when the engine reports an error; ours deliberately does not, because that can lose solutions.
- No hangs and no wrong objective values.

## The fo7_ar3_1 crash and its fix

- **Symptom:** segmentation fault in all three pilot runs.
- **Cause:** at some nodes Ipopt stops with "diverging iterates" and leaves a point with one value above 1e20. Minotaur translates this status to "proven unbounded". That can't be true here, because the instance is convex with a finite optimum. In the crashes, all integer variables of that point were integral while the point violated the constraints. The brancher then had no candidate, and Minotaur's `ParReliabilityBrancher::findBranches` used a null pointer. The serial brancher in `mbnb` has the same unchecked pointer, but it didn't crash in our runs.
- **Fix:** our subclass `MPIReliabilityBrancher` checks for this case first and reports the task as failed. The master retries it once, then gives it up. Core code is unchanged.
- **Tests:** a test that forces the situation crashed the old build in 32 of 32 cases and the new one in none. Of 99 small convex instances, the 87 that finish with both builds have identical objectives, nodes and tasks. The other existing tests that were rerun also pass: 26/26 task failures, 12/12 smoke, 153/153 early finishes.

## Rerun of fo7_ar3_1 with the fix

Same settings as the pilot. MINLPLib optimum: 22.517471.

| run | status | time (s) | objective | bound | gap | nodes | tasks given up |
|---|---|---|---|---|---|---|---|
| mbnbparmpi 1 | ERROR | 1182 | 22.517466 | 21.4957 | 4.54% | 270,375 | 2 of 7,482 |
| mbnbparmpi 2 | ERROR | 1063 | 22.517466 | 22.4192 | 0.44% | 249,660 | 1 of 5,955 |
| mbnbparmpi 3 | ERROR | 1126 | 22.517466 | 20.5313 | 8.82% | 258,627 | 4 of 6,416 |
| mbnb | TIME_LIMIT | 3602 | 24.8504 | 19.3998 | 21.93% | 188,300 | - |

- **No crash any more.** All three runs find the optimal value and finish the whole tree except 1 to 4 tasks, in about 18 to 20 minutes. `mbnb` is still 10% above the optimum after an hour.
- **It still doesn't count as solved,** because optimality isn't proven. The pilot totals stay at 17 of 20, and the averages don't change.
- **Of the 7 tasks given up,** 5 failed with the "unbounded" status above and 2 with an ordinary Ipopt error. All 7 failed the same way on the retry, which repeats the task without changing any Ipopt setting.
- The benchmark script gives these runs the verdict ERROR, not ENGINE_ERROR (its label for runs that fail only through engine errors), because it doesn't know the new failure message yet.

## Limits of these results

- One machine, 7 workers, and only one `mbnb` run per instance in the pilot, so there is no scaling curve.
- The rerun uses a newer build than the pilot. Only the crash check differs.
- The crash fix is not committed yet.

## Open questions

1. **Ipopt failures (Claude Code's suggestion for the next step):** should a failed task be retried with different Ipopt settings or another starting point? This could turn fo7_ar3_1, slay10m, clay0205m and stockcycle into solved runs. Not tested yet.
2. **Larger trees:** why do netmod_dol2, slay10m and batchs201210m need so many more nodes? Two untested candidates: the master creates the first tasks with simple most-fractional branching, and workers don't share pseudocosts. Both are already on the roadmap.
3. **Throughput:** why only about 3.3 times with 7 workers?
4. **Reporting:** should runs like fo7_ar3_1 (optimal value found, a few tasks failed in Ipopt) be listed separately from real errors in the thesis?
