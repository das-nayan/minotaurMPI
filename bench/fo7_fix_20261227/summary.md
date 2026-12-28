# Pilot benchmark: mbnb against mbnbparmpi

1 instances in the aggregates, time limit 3600 s, 4 runs. Commit 92e3aa0-dirty, Release build, 12th Gen Intel(R) Core(TM) i7-12700, mpirun (Open MPI) 4.1.6, MPI_* switches: none, CPUs [0, 2, 4, 6, 8, 10, 12, 14].

Times are wall times measured around the whole process. Repetitions are summarised by their median; an unsolved run counts with the time limit. An instance counts as solved if most of its runs finished within the limit with the right answer.

## Solved instances

|  | mbnb | mbnbparmpi |
| --- | --- | --- |
| instances solved | 0 of 1 | 0 of 1 |
| runs solved | 0 of 1 | 0 of 3 |

## Outcome of all runs

| solver | solved | optimal value found, not proven | optimal value not found | error, crash or hang |
| --- | --- | --- | --- | --- |
| mbnb | 0 | 0 | 1 | 0 |
| mbnbparmpi | 0 | 3 | 0 | 0 |

## Wall time, shifted geometric mean (s, shift 10 s)

|  | instances | mbnb | mbnbparmpi |
| --- | --- | --- | --- |
| all instances | 1 | 3600.0 | 3600.0 |
| all, without clay0304m | 1 | 3600.0 | 3600.0 |

## Node ratio (mbnbparmpi / mbnb)

Of the 0 instances solved by both, 0 have a ratio below 0.5 and 0 below 1. A ratio far below 1 means that a smaller tree, not only parallel work, gave the speedup.

## Performance profile

![performance profile](profile.png)

## Per instance

| instance | class | mbnb (s) | mpi median (s) | mpi min - max (s) | mpi runs solved | speedup | node ratio | tasks (median) | gap at timeout, mbnb | gap at timeout, mpi | verdict mbnb | verdict mpi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fo7_ar3_1 | hard | > 3600 | > 3600 | 3600.0 - 3600.0 | 0/3 | - | - | 6416 | 21.93% | 4.54% | INCONCLUSIVE | ENGINE_ERROR |

mpi = mbnbparmpi. Speedup = mbnb time / mpi median time; >= or <= if one of them timed out. Gap = |objective - bound| / |objective|, median of the repetitions; inf = no solution or no bound yet.

## Optimal value found, not proven

The objective agrees with MINLPLib, but the run did not prove it. These runs count as unsolved above. They are neither wrong answers nor crashes.

| instance | solver | rep | why | wall (s) | gap | failed tasks | tasks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fo7_ar3_1 | mbnbparmpi | 1 | engine failures | 1182.18 | 4.5376% | 2 | 7482 |
| fo7_ar3_1 | mbnbparmpi | 2 | engine failures | 1062.59 | 0.4366% | 1 | 5955 |
| fo7_ar3_1 | mbnbparmpi | 3 | engine failures | 1125.64 | 8.8207% | 4 | 6416 |

## Nodes mbnb pruned after an engine error

mbnb treats such a node as infeasible, without a proof, and may still report OPTIMAL. mbnbparmpi gives up the task instead.

None.

## Runs that are not MATCH

| instance | solver | rep | status | verdict | gap | task retries | reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fo7_ar3_1 | mbnbparmpi | 1 | ERROR | ENGINE_ERROR | 4.5376% | 2 | mpi: Error in solving, 2 failed twice (first: task 1002358) |
| fo7_ar3_1 | mbnb | 1 | TIME_LIMIT | INCONCLUSIVE | 21.9337% | - | time limit |
| fo7_ar3_1 | mbnbparmpi | 2 | ERROR | ENGINE_ERROR | 0.4366% | 1 | mpi: Error in solving, 1 failed twice (first: task 1005587) |
| fo7_ar3_1 | mbnbparmpi | 3 | ERROR | ENGINE_ERROR | 8.8207% | 4 | mpi: Error in solving, 4 failed twice (first: task 1000624) |

## Runs with retried tasks (engine errors)

| instance | rep | retries | given up | status |
| --- | --- | --- | --- | --- |
| fo7_ar3_1 | 1 | 2 | 2 | ERROR |
| fo7_ar3_1 | 2 | 1 | 1 | ERROR |
| fo7_ar3_1 | 3 | 4 | 4 | ERROR |

## Runs with a doubtful setting

Binding not confirmed, or other programs used more than 0.5 cores.

None.
