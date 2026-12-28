# Pilot benchmark: mbnb against mbnbparmpi

20 instances in the aggregates, time limit 3600 s, 84 runs. Commit 92e3aa0, Release build, 12th Gen Intel(R) Core(TM) i7-12700, mpirun (Open MPI) 4.1.6, MPI_* switches: none, CPUs [0, 2, 4, 6, 8, 10, 12, 14].

Times are wall times measured around the whole process. Repetitions are summarised by their median; an unsolved run counts with the time limit. An instance counts as solved if most of its runs finished within the limit with the right answer.

## Solved instances

|  | mbnb | mbnbparmpi |
| --- | --- | --- |
| instances solved | 18 of 20 | 17 of 20 |
| runs solved | 18 of 20 | 50 of 60 |

## Outcome of all runs

| solver | solved | optimal value found, not proven | optimal value not found | error, crash or hang |
| --- | --- | --- | --- | --- |
| mbnb | 18 | 1 | 1 | 0 |
| mbnbparmpi | 50 | 7 | 0 | 3 |

## Wall time, shifted geometric mean (s, shift 10 s)

|  | instances | mbnb | mbnbparmpi |
| --- | --- | --- | --- |
| all instances | 20 | 247.7 | 123.9 |
| all, without clay0304m | 19 | 244.9 | 139.1 |
| solved by both | 16 | 173.3 | 54.3 |
| solved by both, without clay0304m | 15 | 166.7 | 60.2 |

## Node ratio (mbnbparmpi / mbnb)

Of the 16 instances solved by both, 4 have a ratio below 0.5 and 7 below 1. A ratio far below 1 means that a smaller tree, not only parallel work, gave the speedup.

## Performance profile

![performance profile](profile.png)

## Per instance

| instance | class | mbnb (s) | mpi median (s) | mpi min - max (s) | mpi runs solved | speedup | node ratio | tasks (median) | gap at timeout, mbnb | gap at timeout, mpi | verdict mbnb | verdict mpi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smallinvDAXr3b200-220 | easy | 5.9 | 2.8 | 2.7 - 3.1 | 3/3 | 2.14 | 2.00 | 22 | - | - | MATCH | MATCH |
| enpro56pb | easy | 10.3 | 3.6 | 3.5 - 3.7 | 3/3 | 2.88 | 1.10 | 24 | - | - | MATCH | MATCH |
| portfol_classical050_1 | easy | 10.8 | 4.8 | 4.4 - 5.0 | 3/3 | 2.23 | 0.89 | 65 | - | - | MATCH | MATCH |
| syn30m03m | easy | 15.7 | 8.2 | 6.9 - 8.8 | 3/3 | 1.90 | 0.47 | 10 | - | - | MATCH | MATCH |
| squfl025-025 | easy | 22.2 | 19.6 | 19.0 - 19.6 | 3/3 | 1.14 | 3.32 | 61 | - | - | MATCH | MATCH |
| slay10m | easy | 57.6 | > 3600 | 3600.0 - 3600.0 | 0/3 | <= 0.02 | - | 1364 | - | 1.97% | MATCH | ENGINE_ERROR |
| batchs201210m | medium | 98.3 | 103.9 | 98.6 - 107.8 | 3/3 | 0.95 | 2.63 | 202 | - | - | MATCH | MATCH |
| p_ball_10b_5p_3d_m | medium | 111.7 | 4.4 | 4.3 - 4.4 | 3/3 | 25.50 | 0.08 | 41 | - | - | MATCH | MATCH |
| clay0205m | medium | 169.8 | 36.5 | 34.7 - 3600.0 | 2/3 | 4.65 | 0.68 | 938 | - | - | MATCH | ENGINE_ERROR, MATCH |
| stockcycle | medium | 253.4 | 107.8 | 93.2 - 3600.0 | 2/3 | 2.35 | 1.57 | 201 | - | - | MATCH | ENGINE_ERROR, MATCH |
| clay0304m | medium | 307.3 | 7.3 | 7.1 - 7.8 | 3/3 | 41.86 | 0.09 | 95 | - | - | MATCH | MATCH |
| flay05m | medium | 312.5 | 98.5 | 94.0 - 100.7 | 3/3 | 3.17 | 1.38 | 2529 | - | - | MATCH | MATCH |
| procurement2mot | medium | 392.9 | 175.2 | 164.0 - 190.1 | 3/3 | 2.24 | 1.61 | 854 | - | - | MATCH | MATCH |
| m6 | medium | 547.9 | 35.3 | 32.2 - 36.3 | 3/3 | 15.53 | 0.25 | 962 | - | - | MATCH | MATCH |
| netmod_dol2 | medium | 1158.2 | > 3600 | 2388.4 - 3600.0 | 1/3 | <= 0.32 | - | 623 | - | 0.71% | MATCH | INCONCLUSIVE, MATCH |
| unitcommit1 | hard | 3254.1 | 1827.9 | 1810.4 - 1894.3 | 3/3 | 1.78 | 2.42 | 4267 | - | - | MATCH | MATCH |
| sssd16-07 | hard | 2756.7 | 585.7 | 579.6 - 830.7 | 3/3 | 4.71 | 1.15 | 11870 | - | - | MATCH | MATCH |
| rsyn0805m02m | hard | 2247.4 | 386.3 | 215.8 - 422.9 | 3/3 | 5.82 | 0.54 | 2009 | - | - | MATCH | MATCH |
| tls4 | hard | > 3600 | 845.9 | 818.4 - 886.8 | 3/3 | >= 4.26 | - | 8060 | 7.23% | - | INCONCLUSIVE | MATCH |
| fo7_ar3_1 | hard | > 3600 | > 3600 | 3600.0 - 3600.0 | 0/3 | - | - | - | 21.93% | inf% | INCONCLUSIVE | ERROR |

mpi = mbnbparmpi. Speedup = mbnb time / mpi median time; >= or <= if one of them timed out. Gap = |objective - bound| / |objective|, median of the repetitions; inf = no solution or no bound yet.

## Reference instance, not in any aggregate

Linear after presolve: both solvers use the LP engine, not Ipopt.

| instance | class | mbnb (s) | mpi median (s) | mpi min - max (s) | mpi runs solved | speedup | node ratio | tasks (median) | gap at timeout, mbnb | gap at timeout, mpi | verdict mbnb | verdict mpi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pedigree_sp_top4_350tr | reference | 2631.6 | 650.8 | 647.1 - 659.9 | 3/3 | 4.04 | 0.90 | 14802 | - | - | MATCH | MATCH |

## Optimal value found, not proven

The objective agrees with MINLPLib, but the run did not prove it. These runs count as unsolved above. They are neither wrong answers nor crashes.

| instance | solver | rep | why | wall (s) | gap | failed tasks | tasks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| slay10m | mbnbparmpi | 1 | engine failures | 87.20 | 1.7079% | 11 | 1233 |
| stockcycle | mbnbparmpi | 1 | engine failures | 95.07 | 0.8189% | 1 | 194 |
| tls4 | mbnb | 1 | time limit | 3601.89 | 7.2289% | - | - |
| slay10m | mbnbparmpi | 2 | engine failures | 85.19 | 1.9660% | 11 | 1539 |
| netmod_dol2 | mbnbparmpi | 2 | time limit | 3610.68 | 2.0505% | 0 | 253 |
| slay10m | mbnbparmpi | 3 | engine failures | 86.29 | 2.0276% | 5 | 1364 |
| clay0205m | mbnbparmpi | 3 | engine failures | 37.06 | 8.4524% | 1 | 891 |
| netmod_dol2 | mbnbparmpi | 3 | time limit | 3609.70 | 0.7137% | 0 | 623 |

## Nodes mbnb pruned after an engine error

mbnb treats such a node as infeasible, without a proof, and may still report OPTIMAL. mbnbparmpi gives up the task instead.

| instance | nodes |
| --- | --- |
| clay0205m | 1 |
| stockcycle | 13 |
| clay0304m | 1 |

## Runs that are not MATCH

| instance | solver | rep | status | verdict | gap | task retries | reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| slay10m | mbnbparmpi | 1 | ERROR | ENGINE_ERROR | 1.7079% | 11 | mpi: Error in solving, 11 failed twice (first: task 1000131) |
| stockcycle | mbnbparmpi | 1 | ERROR | ENGINE_ERROR | 0.8189% | 6 | mpi: Error in solving, 1 failed twice (first: task 1000049) |
| fo7_ar3_1 | mbnbparmpi | 1 | ERROR | ERROR | inf% | 0 | mpi: no RESULT line, exit code 139 |
| tls4 | mbnb | 1 | TIME_LIMIT | INCONCLUSIVE | 7.2289% | - | time limit |
| fo7_ar3_1 | mbnb | 1 | TIME_LIMIT | INCONCLUSIVE | 21.9337% | - | time limit |
| slay10m | mbnbparmpi | 2 | ERROR | ENGINE_ERROR | 1.9660% | 11 | mpi: Error in solving, 11 failed twice (first: task 1000186) |
| netmod_dol2 | mbnbparmpi | 2 | TIME_LIMIT | INCONCLUSIVE | 2.0505% | 0 | time limit |
| fo7_ar3_1 | mbnbparmpi | 2 | ERROR | ERROR | inf% | 1 | mpi: no RESULT line, exit code 139 |
| slay10m | mbnbparmpi | 3 | ERROR | ENGINE_ERROR | 2.0276% | 5 | mpi: Error in solving, 5 failed twice (first: task 1000099) |
| clay0205m | mbnbparmpi | 3 | ERROR | ENGINE_ERROR | 8.4524% | 1 | mpi: Error in solving, 1 failed twice (first: task 1000343) |
| netmod_dol2 | mbnbparmpi | 3 | TIME_LIMIT | INCONCLUSIVE | 0.7137% | 0 | time limit |
| fo7_ar3_1 | mbnbparmpi | 3 | ERROR | ERROR | inf% | 1 | mpi: no RESULT line, exit code 139 |

## Runs with retried tasks (engine errors)

| instance | rep | retries | given up | status |
| --- | --- | --- | --- | --- |
| slay10m | 1 | 11 | 11 | ERROR |
| stockcycle | 1 | 6 | 1 | ERROR |
| slay10m | 2 | 11 | 11 | ERROR |
| stockcycle | 2 | 4 | 0 | OPTIMAL |
| fo7_ar3_1 | 2 | 1 | 1 | ERROR |
| slay10m | 3 | 5 | 5 | ERROR |
| clay0205m | 3 | 1 | 1 | ERROR |
| stockcycle | 3 | 4 | 0 | OPTIMAL |
| fo7_ar3_1 | 3 | 1 | 1 | ERROR |

## Excluded instances

| instance | reason |
| --- | --- |
| watercontamination0202r | Ipopt fails at the root, mbnb prunes that node and wrongly reports infeasible (library value 97.90) |
| p_ball_15b_5p_2d_m | mbnb's objective is 1.7e-4 below the library value, outside the tolerance used at selection (1e-5 relative); it is inside the present one |

## Runs with a doubtful setting

Binding not confirmed, or other programs used more than 0.5 cores.

- smallinvDAXr3b200-220 mbnbparmpi #1: pinned 0 2 4 6 8 10 12 14, other programs used 1.02 cores
- enpro56pb mbnbparmpi #1: pinned 0 2 4 6 8 10 12 14, other programs used 0.59 cores
- syn30m03m mbnbparmpi #1: pinned 0 2 4 6 8 10 12 14, other programs used 0.62 cores
- p_ball_10b_5p_3d_m mbnbparmpi #1: pinned 0 2 4 6 8 10 12 14, other programs used 0.51 cores
- fo7_ar3_1 mbnbparmpi #1: pinned 0 2 4 6 8 10 12 14, other programs used 7.04 cores
- fo7_ar3_1 mbnbparmpi #2: pinned 0 2 4 6 8 10 12 14, other programs used 7.04 cores
- fo7_ar3_1 mbnbparmpi #3: pinned 0 2 4 6 8 10 12 14, other programs used 7.04 cores
