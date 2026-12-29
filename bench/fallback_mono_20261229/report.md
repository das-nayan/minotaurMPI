# Ipopt fallback with `mu_strategy monotone` (2026-12-29)

The fallback of 2026-12-28 repeated the options of a task's first solve, so it could not rescue failures there. Now it uses `mu_strategy monotone` (Minotaur uses `adaptive`). Cold start and 10,000 iterations are unchanged. Same options for every instance.

Release, Ipopt with MUMPS, master + 7 workers on P-cores, 1 h limit. All objectives match MINLPLib. "Failed" and "rescued" are node + strong-branching solves.

| Instance | Run | Status | Time (s) | Objective | Bound | Gap | Nodes | Failed | Rescued | Tasks given up |
|---|---|---|---|---|---|---|---|---|---|---|
| slay10m | adaptive (12-28) | ERROR | 61.1 | 129579.88 | 119642.38 | 7.67% | 13,260 | 2 + 5 | 0 + 5 | 1 |
| slay10m | monotone 1 | OPTIMAL | 67.1 | 129579.88 | 129579.88 | 0 | 13,200 | 0 + 4 | 0 + 4 | 0 |
| slay10m | monotone 2 | OPTIMAL | 68.5 | 129579.88 | 129579.88 | 0 | 13,251 | 2 + 4 | 2 + 4 | 0 |
| slay10m | monotone 3 | OPTIMAL | 81.7 | 129579.88 | 129579.88 | 0 | 16,947 | 2 + 4 | 2 + 4 | 0 |
| fo7_ar3_1 | adaptive (12-28) | ERROR | 1185.0 | 22.517466 | 22.174903 | 1.52% | 245,909 | 47 + 4 | 42 + 4 | 1 |
| fo7_ar3_1 | monotone | OPTIMAL | 1128.0 | 22.517466 | 22.517466 | 0 | 241,245 | 51 + 0 | 51 + 0 | 0 |
| clay0205m | adaptive (12-28) | OPTIMAL | 29.4 | 8092.4977 | 8092.4977 | 0 | 14,025 | 3 + 0 | 3 + 0 | 0 |
| clay0205m | monotone | OPTIMAL | 25.4 | 8092.4977 | 8092.4977 | 0 | 13,953 | 0 + 1 | 0 + 1 | 0 |
| stockcycle | adaptive (12-28) | OPTIMAL | 126.4 | 119948.67 | 119948.67 | 0 | 46,921 | 10 + 19 | 10 + 19 | 0 |
| stockcycle | monotone | OPTIMAL | 132.4 | 119948.67 | 119948.67 | 0 | 51,571 | 4 + 34 | 4 + 34 | 0 |

- **Failed solves without a warm start:** 12 of 12 rescued (slay10m 4, fo7_ar3_1 8). With the old options, two traced slay10m runs rescued 0 of 10.
- **Failed solves with a warm start:** 94 of 94 rescued.
- slay10m run 1 had no failed node solve, so only runs 2 and 3 test the fix there.
- "Restoration failed" (pruned as infeasible by Minotaur, also in `mbnb`) still can't be seen by the fallback: 393 times on fo7_ar3_1.
- clay0205m and stockcycle were run later the same day with the frozen build. All their failures had a warm start; clay0205m had no failed node solve.
- **Regression** (`regression.txt`): at np 2, 98 of 99 instances are unchanged; 13 of them were compared under a node limit. Only jit1 changed, from 10 to 12 nodes, because of a rescued strong-branching solve, as on 12-28.
- The measured build is frozen: `freeze.txt`.
