# NlPresHandler: node presolve ignores the objective constant, so `mbnb` can report a wrong optimum

## Summary

`NlPresHandler::simplePresolve` compares the incumbent value, which **includes** the objective's constant term, with an objective bound that **excludes** it. If the constant is negative, node presolve can discard nodes, or fix binary variables, that lead to better solutions. `mbnb` then reports a suboptimal solution as `Optimal solution found` with gap 0.

- **Affected:** upstream `master` at `9c1be4c` (2026-12-13), unmodified, Release build. Also `61ff6ee` (2026-08-10); `NlPresHandler.cpp` is identical in both.
- **File:** `src/base/NlPresHandler.cpp`, functions `simplePresolve` and `fixObjBins_`
- **Workaround:** `--nl_presolve 0`
- **Proposed fix:** one line, see below

## How to reproduce

Use `st_test3` from MINLPLib (convex MIQP, optimum -7). The binary `x10` (variables numbered from 0, as in the `.nl` file) has a negative cost and appears in no constraint except `x10 <= 1`. It is therefore 1 in every optimal solution, and presolve turns its cost into a constant. Changing that cost from -1 to -101 must move the optimum from -7 to -107 and change nothing else.

```bash
sed '/^G0 /,$ s/^10 -1$/10 -101/' st_test3.nl > st_c101.nl

mbnb st_c101.nl                    # -105   wrong
mbnb --nl_presolve 0 st_c101.nl    # -107   correct
```

Output of the first command (shortened):

```
mbnb: best solution value = -105.0000
mbnb: gap = 0.0000
mbnb: status of branch-and-bound = Optimal solution found
```

The optimum was checked by enumerating all 5488 feasible integer points. The best value is -107, at

```
x = (0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 3, 0)
```

### Results for different costs of `x10`

| Cost of `x10` | Correct optimum | `mbnb` | `mbnb --nl_presolve 0` | `mbnb` with the fix |
|---:|---:|---:|---:|---:|
| -1 (original) | -7 | -7 | -7 | -7 |
| -2 | -8 | -8 | -8 | -8 |
| -4 | -10 | **-8** | -10 | -10 |
| -6 | -12 | **-10** | -12 | -12 |
| -8 | -14 | **-12** | -14 | -14 |
| -10 | -16 | **-14** | -16 | -16 |
| -11 | -17 | **-15** | -17 | -17 |
| -21 | -27 | **-25** | -27 | -27 |
| -101 | -107 | **-105** | -107 | -107 |

The results are the same with the default engines and with `--nlp_engine ipopt --qp_engine None`. `--presolve 0` also gives the correct values. `mbnbpar` (1 and 8 threads) was correct in all nine cases; with 1 thread on the -101 case, a debugger showed that it never reached the faulty comparison.

## Cause

Presolve removes variables that it can fix and moves their cost into the objective constant. `simplePresolve` then does this:

```cpp
double ub = (s_pool) ? s_pool->getBestSolutionValue() : INFINITY;   // includes the constant
...
if(ub < INFINITY) {
  fixObjBins_(p, ub, &changed, &mods, status);
```

`fixObjBins_` bounds the objective from its linear and nonlinear parts only:

```cpp
olb = lfl + nlfl;                      // does not include the constant
...
} else if(olb > ub) {
  status = SolvedInfeasible;           // (1) discards the node
...
if(a0 > 0 && olb + a0 > ub) {          // (2) fixes a binary at 0
...
} else if(a0 < 0 && olb - a0 > ub) {   // (2) fixes a binary at 1
```

With constant `c`, the correct test in (1) is `olb + c > ub`, and the same shift applies in (2).

- **`c < 0`:** the tests are too strict and can cut off better solutions.
- **`c > 0`:** the tests are only weaker than they could be. No wrong answers, but some reductions are missed.

`LinearHandler::simplePresolve` does the equivalent step correctly:

```cpp
status = varBndsFromObj_(
    p, spool->getBestSolutionValue() - p->getObjective()->getConstant(),
    false, &changed, &mods);
```

### Values seen in a debugger

Both effects occur at the root node of `mbnb`, after a first solution was found before the root was processed.

**Node discarded (cost -101, constant -105):**

| | Value |
|---|---:|
| Incumbent `ub` | -105 |
| `olb`, without the constant | -14 |
| Test in the code | -14 > -105 is true, so the root is discarded |
| Correct test | -14 - 105 = -119 > -105 is false, so the root must be kept |

**Binary wrongly fixed (cost -10, constant -14):**

| | Value |
|---|---:|
| Incumbent `ub` | -14 |
| `olb`, without the constant | -14 |
| Coefficient `a0` of `x6` | 1 |
| Test in the code | -14 + 1 = -13 > -14 is true, so `x6` is fixed at 0 |
| Correct test | -13 - 14 = -27 > -14 is false, so `x6` must stay free |

`x6 = 1` in the optimal solution above.

## Proposed fix

Subtract the constant before the call, as `LinearHandler` does:

```diff
--- a/src/base/NlPresHandler.cpp
+++ b/src/base/NlPresHandler.cpp
@@ -1062,7 +1062,9 @@
       break;
     }
     if(ub < INFINITY) {
-      fixObjBins_(p, ub, &changed, &mods, status);
+      // fixObjBins_ bounds the objective without its constant term.
+      fixObjBins_(p, ub - p->getObjective()->getConstant(), &changed, &mods,
+                  status);
       if(SolvedInfeasible == status) {
         break;
       }
```

### Tests of the fix

- All nine cases above are correct with it.
- `mbnb` was run with and without the fix on the 376 convex MINLPLib instances (6 s limit, default options). The 190 instances that finished gave the same objective and node count in both builds (`flay04h` was borderline and was rerun with a longer limit). None of the unmodified library instances solved in this test shows the bug in `mbnb`, so the library alone does not reveal it.

## When it occurs

All of these are needed:
1. The problem is nonlinear and node presolve is on (the default).
2. The objective has a negative constant after conversion to minimisation. Presolve creates one by itself when it removes fixed variables with negative cost.
3. A solution is known when a node is presolved, for example from a heuristic.
4. The incumbent is below the node's bound computed without the constant.

The original `st_test3` meets the first three conditions, with a constant of -5. `mbnb` still solves it correctly, because its incumbent at the root (-5) is above `olb` (-14, then -7).

## How we found it: a parallel solver on the unmodified `st_test3`

We are building an MPI branch-and-bound solver on top of Minotaur. A master process branches a few times and sends the resulting subproblems to workers. Each worker solves its subproblem with the same handlers as `mbnb`, including `NlPresHandler`, and starts from the best solution found so far.

With one master and one worker, it returned -6 on the original `st_test3` instead of -7. This is what happened:

1. The master solved the root relaxation and branched on `x6`, which gave two subproblems.
2. The first subproblem gave a solution with value -6.
3. The second subproblem (`x6 = 1`) contains the optimal solution. It started with the incumbent -6.
4. Node presolve kept the node at first, and its relaxation was solved. Presolve then ran again with tighter variable bounds and discarded the node.

| Second subproblem, constant -5 | `olb` | Incumbent `ub` | Test in the code (`olb > ub`) | Correct test (`olb - 5 > ub`) |
|---|---:|---:|---|---|
| First presolve | -13 | -6 | false, kept | -18 > -6 is false, keep |
| Presolve after the relaxation | -4 | -6 | **true, discarded** | -9 > -6 is false, **keep** |

### Why the parallel solver hits it and `mbnb` does not

- `mbnb` solves `st_test3` in a single node, starting from a weak incumbent (-5). `olb` is -14 and then -7, so the test is false both times.
- In the parallel solver, the second subproblem starts with a better incumbent (-6). Its variable bounds are also tighter, which raises `olb`. Both make the faulty test more likely to be true.

Splitting the problem and passing on a known solution are both valid, so a correct test must handle them. With other numbers of workers the problem is split differently, and the runs we tried returned -7.

### The parallel code is not the cause

We gave serial `mbnb` the same situation: `st_test3` with `x6` fixed at 1, and the incumbent value in the solution pool set to -6 in a debugger. The constant is -4 here, because presolve also removes `x6`.

| `mbnb` | `olb` after the relaxation | Test in the code | Result |
|---|---:|---|---|
| Default | -5 | -5 > -6 is true (correct: -9 > -6 is false) | node discarded, -7 is lost |
| `--nl_presolve 0` | not computed | not run | -7 found |

The parallel solver also returns -7 with `--nl_presolve 0`, or when the constant is subtracted as proposed above.

## Environment

Linux x86_64, GCC 13.3.0, engines filter-sqp/bqpd and Ipopt.
