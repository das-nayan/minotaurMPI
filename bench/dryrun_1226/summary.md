# Pilot benchmark: mbnb, mbnbpar, mbnbparmpi

2 instances in the aggregates, time limit 3600 s, 6 runs. Commit 8a1a60c-dirty, Release build, 12th Gen Intel(R) Core(TM) i7-12700, mpirun (Open MPI) 4.1.6, MPI_* switches: none, CPUs [0, 2, 4, 6, 8, 10, 12, 14].

Times are wall times measured around the whole process. Repetitions are summarised by their median; an unsolved run counts with the time limit. An instance counts as solved if most of its runs finished within the limit with the right answer.

## Solved instances

|  | mbnb | mbnbpar | mbnbparmpi |
| --- | --- | --- | --- |
| instances solved | 2 of 2 | 2 of 2 | 2 of 2 |
| runs solved | 2 of 2 | 2 of 2 | 2 of 2 |

## Wall time, shifted geometric mean (s, shift 10 s)

|  | instances | mbnb | mbnbpar | mbnbparmpi |
| --- | --- | --- | --- | --- |
| all instances | 2 | 12.9 | 10.8 | 8.3 |
| all without clay0304m | 2 | 12.9 | 10.8 | 8.3 |
| solved by all three | 2 | 12.9 | 10.8 | 8.3 |
| solved by all, without clay0304m | 2 | 12.9 | 10.8 | 8.3 |

## Performance profile

Not drawn: matplotlib is not installed.

## Per instance

| instance | class | solver | runs solved | median time (s) | min - max (s) | speedup vs mbnb | nodes / mbnb nodes | gap at timeout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smallinvDAXr3b200-220 | easy | mbnb | 1/1 | 6.1 | - | - | - | - |
|  |  | mbnbpar | 1/1 | 3.0 | - | 2.06 | 1.03 | - |
|  |  | mbnbparmpi | 1/1 | 2.7 | - | 2.25 | 2.04 | - |
| squfl025-025 | easy | mbnb | 1/1 | 22.6 | - | - | - | - |
|  |  | mbnbpar | 1/1 | 23.4 | - | 0.97 | 1.09 | - |
|  |  | mbnbparmpi | 1/1 | 16.2 | - | 1.39 | 3.33 | - |

Speedups marked >= are lower limits, because mbnb timed out. Node ratios are given only if both solvers finished. Gap = |objective - bound| / |objective|, median of the repetitions.

## Runs that are not MATCH

None.

## Runs with retried tasks (engine errors)

None.

## Runs with a doubtful setting

Binding not confirmed, or other programs used more than 0.5 cores.

None.
