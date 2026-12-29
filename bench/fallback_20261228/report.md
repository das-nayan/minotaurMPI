| instance | run | status | time (s) | objective | bound | gap % | nodes | failed solves (node + SB) | fallback tried | fallback ok (node + SB) | tasks retried / given up | restoration failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| slay10m | mbnb, pilot | OPTIMAL | 57.6 | 129579.88 | 129579.88 | 0.00 | 4890 | >= 0 | - | - | - | 0 |
| slay10m | 7 workers, pilot 1 | ERROR | 87.2 | 129579.88 | 127366.75 | 1.71 | 26737 | >= 23 | - | - | 11 / 11 | 0 |
| slay10m | 7 workers, pilot 2 | ERROR | 85.2 | 129579.88 | 127032.39 | 1.97 | 26670 | >= 28 | - | - | 11 / 11 | 0 |
| slay10m | 7 workers, pilot 3 | ERROR | 86.3 | 129579.88 | 126952.56 | 2.03 | 26958 | >= 13 | - | - | 5 / 5 | 0 |
| slay10m | 7 workers, new build, fallback off | OPTIMAL | 58.0 | 129579.88 | 129579.88 | 0.00 | 12618 | 0 + 4 | 0 | 0 + 0 | 0 / 0 | 0 |
| slay10m | **7 workers, fallback** | ERROR | 61.1 | 129579.88 | 119642.38 | 7.67 | 13260 | 2 + 5 | 7 | 0 + 5 | 1 / 1 | 0 |
| clay0205m | mbnb, pilot | OPTIMAL | 169.8 | 8092.4977 | 8092.4977 | 0.00 | 20462 | >= 1 | - | - | - | 0 |
| clay0205m | 7 workers, pilot 1 | OPTIMAL | 34.7 | 8092.4972 | 8092.4972 | 0.00 | 13330 | >= 0 | - | - | 0 / 0 | 0 |
| clay0205m | 7 workers, pilot 2 | OPTIMAL | 36.5 | 8092.4977 | 8092.4977 | 0.00 | 14588 | >= 0 | - | - | 0 / 0 | 0 |
| clay0205m | 7 workers, pilot 3 | ERROR | 37.1 | 8092.4977 | 7408.4846 | 8.45 | 14531 | >= 2 | - | - | 1 / 1 | 1 |
| clay0205m | 7 workers, new build, fallback off | ERROR | 28.4 | 8092.4977 | 3189.999 | 60.58 | 11109 | 3 + 1 | 0 | 0 + 0 | 2 / 1 | 0 |
| clay0205m | **7 workers, fallback** | OPTIMAL | 29.4 | 8092.4977 | 8092.4977 | 0.00 | 14025 | 3 + 0 | 3 | 3 + 0 | 0 / 0 | 1 |
| stockcycle | mbnb, pilot | OPTIMAL | 253.4 | 119948.67 | 119948.67 | 0.00 | 23377 | >= 13 | - | - | - | 0 |
| stockcycle | 7 workers, pilot 1 | ERROR | 95.1 | 119948.67 | 118966.38 | 0.82 | 24781 | >= 10 | - | - | 6 / 1 | 0 |
| stockcycle | 7 workers, pilot 2 | OPTIMAL | 93.2 | 119948.67 | 119948.67 | 0.00 | 37604 | >= 16 | - | - | 4 / 0 | 0 |
| stockcycle | 7 workers, pilot 3 | OPTIMAL | 107.8 | 119948.67 | 119948.67 | 0.00 | 35686 | >= 38 | - | - | 4 / 0 | 0 |
| stockcycle | 7 workers, new build, fallback off | ERROR | 189.8 | 119948.67 | 117916.2 | 1.69 | 53784 | 8 + 178 | 0 | 0 + 0 | 5 / 3 | 0 |
| stockcycle | **7 workers, fallback** | OPTIMAL | 126.5 | 119948.67 | 119948.67 | 0.00 | 46921 | 10 + 19 | 29 | 10 + 19 | 0 / 0 | 0 |
| fo7_ar3_1 | mbnb, pilot | TIME_LIMIT | 3601.9 | 24.8504 | 19.3998 | 21.93 | 188300 | >= 0 | - | - | - | 244 |
| fo7_ar3_1 | 7 workers, pilot 1 | ERROR | 1182.2 | 22.517466 | 21.495703 | 4.54 | 270375 | >= 0 | - | - | 2 / 2 | 423 |
| fo7_ar3_1 | 7 workers, pilot 2 | ERROR | 1062.6 | 22.517466 | 22.419153 | 0.44 | 249660 | >= 0 | - | - | 1 / 1 | 355 |
| fo7_ar3_1 | 7 workers, pilot 3 | ERROR | 1125.6 | 22.517466 | 20.531261 | 8.82 | 258627 | >= 4 | - | - | 4 / 4 | 364 |
| fo7_ar3_1 | **7 workers, fallback** | ERROR | 1185.0 | 22.517466 | 22.174903 | 1.52 | 245909 | 47 + 4 | 51 | 42 + 4 | 1 / 1 | 375 |
