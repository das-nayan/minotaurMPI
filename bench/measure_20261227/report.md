## B1. Where worker time goes (share of 7 workers x wall time)

| instance | wall (s) | node NLP solves | strong branching | task setup + teardown | idle, first task | idle, later | communication | start and end of program | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flay05m | 93.5 | 87.91% | 8.74% | 0.39% | 0.12% | 1.69% | 0.10% | 0.41% | 0.65% |
| procurement2mot | 173.4 | 75.28% | 19.19% | 0.09% | 0.26% | 4.59% | 0.04% | 0.24% | 0.31% |
| sssd16-07 | 640.4 | 92.60% | 4.73% | 0.13% | 0.02% | 1.70% | 0.05% | 0.06% | 0.72% |
| unitcommit1 | 1810.7 | 80.86% | 16.38% | 0.09% | 0.09% | 1.81% | 0.01% | 0.02% | 0.73% |

## B2. Strong branching and NLP solves per node

| instance | SB per node, ours | mbnb | SB solves, ours | mbnb | all solves per node, ours | mbnb |
| --- | --- | --- | --- | --- | --- | --- |
| flay05m | 0.1079 | 0.0051 | 7330 | 258 | 1.113 | 0.987 |
| procurement2mot | 0.5027 | 0.0090 | 8328 | 90 | 1.491 | 1.008 |
| sssd16-07 | 0.0573 | 0.0019 | 24352 | 644 | 1.069 | 1.002 |
| unitcommit1 | 0.2521 | 0.0207 | 31874 | 1122 | 1.246 | 1.008 |

## B3. Cost of a node NLP solve

| instance | ms per solve, ours | mbnb | ratio | Ipopt iterations per solve, ours | mbnb | us per iteration, ours | mbnb | ratio | ms per SB solve, ours | mbnb | throughput ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flay05m | 8.42 | 6.41 | 1.31 | 18.7 | 18.2 | 450 | 353 | 1.27 | 7.80 | 4.65 | 4.62 |
| procurement2mot | 55.83 | 39.54 | 1.41 | 50.4 | 47.1 | 1109 | 840 | 1.32 | 27.97 | 19.89 | 3.81 |
| sssd16-07 | 9.65 | 7.85 | 1.23 | 21.1 | 21.1 | 458 | 373 | 1.23 | 8.70 | 7.45 | 5.25 |
| unitcommit1 | 81.58 | 59.16 | 1.38 | 29.1 | 28.7 | 2802 | 2064 | 1.36 | 65.13 | 48.69 | 4.19 |

## B4. mbnb for 60 s: one copy alone against 8 copies on 8 cores

| instance | us per iteration, alone | 8 copies | slowdown | nodes, alone | 8 copies (mean) | nodes ratio |
| --- | --- | --- | --- | --- | --- | --- |
| flay05m | 341 | 394 | 1.16 | 10620 | 9148 | 1.16 |
| procurement2mot | 826 | 1002 | 1.21 | 1544 | 1259 | 1.23 |
| sssd16-07 | 355 | 428 | 1.21 | 7063 | 5709 | 1.24 |
| unitcommit1 | 2000 | 2563 | 1.28 | 275 | 196 | 1.40 |

## C. Tree size

| instance | run | nodes | / mbnb | tasks | wall (s) | SB solves | status | gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| netmod_dol2 | mbnb | 2243 | 1.00 | - | 1158.22 | 3332 | OPTIMAL | 0.0000% |
| netmod_dol2 | (1) w=1, one task | 2244 | 1.00 | 1 | 1156.07 | 3332 | OPTIMAL | 0% |
| netmod_dol2 | (2) w=1, split | 2544 | 1.13 | 2 | 1400.99 | 4296 | OPTIMAL | 0% |
| netmod_dol2 | (2b) w=1, 14 tasks | 13705 | 6.11 | 1 | 3600.39 | 2886 | TIME_LIMIT | 14.14678375% |
| netmod_dol2 | (3) w=7, pilot, 3 runs | 21668 / 32868 / 32713 | 9.66 / 14.65 / 14.58 | 649 / 253 / 623 | 2388.45 / 3610.68 / 3609.70 | 33658 / 54346 / 52058 | OPTIMAL / TIME_LIMIT / TIME_LIMIT | 0.0000% / 2.0505% / 0.7137% |
| slay10m | mbnb | 4890 | 1.00 | - | 57.58 | 360 | OPTIMAL | 0.0000% |
| slay10m | (1) w=1, one task | 4891 | 1.00 | 1 | 57.96 | 360 | OPTIMAL | 0% |
| slay10m | (2) w=1, split | 5493 | 1.12 | 2 | 71.52 | 706 | OPTIMAL | 0% |
| slay10m | (2b) w=1, 14 tasks | 71819 | 14.69 | 10 | 971.78 | 3830 | OPTIMAL | 0% |
| slay10m | (3) w=7, pilot, 3 runs | 26737 / 26670 / 26958 | 5.47 / 5.45 / 5.51 | 1233 / 1539 / 1364 | 87.20 / 85.19 / 86.29 | 10336 / 9980 / 10870 | ERROR / ERROR / ERROR | 1.7079% / 1.9660% / 2.0276% |
| batchs201210m | mbnb | 1332 | 1.00 | - | 98.30 | 210 | OPTIMAL | 0.0000% |
| batchs201210m | (1) w=1, one task | 1333 | 1.00 | 1 | 98.46 | 210 | OPTIMAL | 0% |
| batchs201210m | (2) w=1, split | 1516 | 1.14 | 2 | 121.57 | 402 | OPTIMAL | 0% |
| batchs201210m | (2b) w=1, 14 tasks | 2920 | 2.19 | 12 | 287.14 | 1468 | OPTIMAL | 0% |
| batchs201210m | (3) w=7, pilot, 3 runs | 3497 / 3384 / 3569 | 2.63 / 2.54 / 2.68 | 202 / 220 / 191 | 107.75 / 103.94 / 98.62 | 3044 / 3424 / 2980 | OPTIMAL / OPTIMAL / OPTIMAL | 0.0000% / 0.0000% / 0.0000% |
| squfl025-025 | mbnb | 762 | 1.00 | - | 22.23 | 90 | OPTIMAL | 0.0000% |
| squfl025-025 | (1) w=1, one task | 763 | 1.00 | 1 | 22.59 | 90 | OPTIMAL | 0% |
| squfl025-025 | (2) w=1, split | 1735 | 2.28 | 2 | 50.28 | 134 | OPTIMAL | 0% |
| squfl025-025 | (2b) w=1, 14 tasks | 1893 | 2.48 | 14 | 71.96 | 628 | OPTIMAL | 0% |
| squfl025-025 | (3) w=7, pilot, 3 runs | 2559 / 2500 / 2532 | 3.36 / 3.28 / 3.32 | 61 / 61 / 59 | 19.56 / 19.58 / 19.03 | 996 / 1032 / 982 | OPTIMAL / OPTIMAL / OPTIMAL | 0.0000% / 0.0000% / 0.0000% |
