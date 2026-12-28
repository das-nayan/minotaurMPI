#!/usr/bin/env python3
"""Writes report.md from the logs of run.py and of the pilot."""
import csv, re, statistics as st, sys
from pathlib import Path
OUT = Path(__file__).resolve().parent; LOGS = OUT / "logs"; PILOT = OUT.parent / "pilot_20261226"
B = ["flay05m", "procurement2mot", "sssd16-07", "unitcommit1"]
C = ["netmod_dol2", "slay10m", "batchs201210m", "squfl025-025"]
rows = {(r["instance"], r["variant"]): r for r in csv.DictReader(open(OUT / "results.csv"))}
pilot = list(csv.DictReader(open(PILOT / "results.csv")))
out = []; say = lambda *x: out.append(" ".join(map(str, x)))


def table(head, body):
    for r in [head, ["---"] * len(head), *body]: say("| " + " | ".join(map(str, r)) + " |")
    say()


def mbnb_stats(log):
    """Counts and times that mbnb --log_level 3 prints; the engine's clock is CPU time."""
    t = log.read_text(errors="replace")
    g = lambda k: float(re.findall(re.escape(k) + r"\s*= (\S+)", t)[-1])
    return dict(nodes=g("BranchAndBound: nodes processed"), solves=g("Ipopt: total calls"), sb=g("Ipopt: strong branching calls"),
                t=g("Ipopt: total time in solving"), tsb=g("Ipopt: time in str branching"), it=g("Ipopt: total iterations"),
                itsb=g("Ipopt: strong br iterations"), wall=g("mbnb: wall time used (s)"))


def timing(log):
    """Sum over the workers of the timing lines."""
    w = [{k: float(v) for k, v in re.findall(r"(\w+)=(\S+)", l)} for l in re.findall(r"timing: (.*)", log.read_text(errors="replace"))]
    return {k: sum(x[k] for x in w) for k in w[0]}, w


def brancher(log):
    """Strong-branching solves in the finished tasks, from the brancher lines."""
    return sum(map(int, re.findall(r"strBrCalls=(\d+)", log.read_text(errors="replace"))))


def msolve(t, n): return f"{1000 * t / n:.2f}" if n else "-"


if all((i, "w7") in rows and (i, "mbnb") in rows for i in B):
    share, counts, speed = [], [], []
    for i in B:
        s, w = timing(LOGS / f"{i}.w7.log"); m = mbnb_stats(LOGS / f"{i}.mbnb.log"); r = rows[i, "w7"]
        W = float(r["wall"]); tot = 7 * W                    # worker-seconds of the whole run
        start = tot - s["wall"]                              # reading, presolve, MPI start and end
        cat = [s["nlp"] - s["nlpSB"], s["nlpSB"], s["setup"] + s["teardown"], s["idleFirst"], s["idle"] + s["idleEnd"], s["comm"], start]
        other = tot - sum(cat)
        share.append([i, f"{W:.1f}"] + [f"{100 * c / tot:.2f}%" for c in cat + [other]])
        counts.append([i, f"{s['solvesSB'] / s['nodes']:.4f}", f"{m['sb'] / m['nodes']:.4f}", f"{int(s['solvesSB'])}", f"{int(m['sb'])}",
                       f"{s['solves'] / s['nodes']:.3f}", f"{m['solves'] / m['nodes']:.3f}"])
        a, b = s["nlp"] - s["nlpSB"], m["t"] - m["tsb"]; na, nb = s["solves"] - s["solvesSB"], m["solves"] - m["sb"]
        ia, ib = s["iters"] - s["itersSB"], m["it"] - m["itsb"]
        thr = (float(r["nodes"]) / W) / (m["nodes"] / float(rows[i, "mbnb"]["wall"]))
        speed.append([i, msolve(a, na), msolve(b, nb), f"{(a / na) / (b / nb):.2f}", f"{ia / na:.1f}", f"{ib / nb:.1f}", f"{1e6 * a / ia:.0f}", f"{1e6 * b / ib:.0f}",
                      f"{(a / ia) / (b / ib):.2f}", msolve(s["nlpSB"], s["solvesSB"]), msolve(m["tsb"], m["sb"]), f"{thr:.2f}"])
        print(i, "cpu/task", round(s["cpu"] / s["task"], 4), "nodes", r["nodes"], "worker nodes", int(s["nodes"]), "node share by worker", [int(x["nodes"]) for x in w],
              "idle", [round(x["idle"] + x["idleEnd"], 1) for x in w], "failed", s["failed"], "process-nlp", round((s["process"] - s["nlp"]) / tot, 4), "tree-process", round((s["tree"] - s["process"]) / tot, 4))
    say("## B1. Where worker time goes (share of 7 workers x wall time)\n")
    table(["instance", "wall (s)", "node NLP solves", "strong branching", "task setup + teardown", "idle, first task", "idle, later", "communication", "start and end of program", "other"], share)
    say("## B2. Strong branching and NLP solves per node\n")
    table(["instance", "SB per node, ours", "mbnb", "SB solves, ours", "mbnb", "all solves per node, ours", "mbnb"], counts)
    say("## B3. Cost of a node NLP solve\n")
    table(["instance", "ms per solve, ours", "mbnb", "ratio", "Ipopt iterations per solve, ours", "mbnb", "us per iteration, ours", "mbnb", "ratio", "ms per SB solve, ours", "mbnb", "throughput ratio"], speed)

cont = []
for i in B:
    one, many = LOGS / f"{i}.x1.0.log", [LOGS / f"{i}.x8.{k}.log" for k in range(8)]
    if not all(l.is_file() and "strong br iterations" in l.read_text(errors="replace") for l in [one, *many]): continue
    q = lambda d: 1e6 * d["t"] / d["it"]
    a, b = mbnb_stats(one), [mbnb_stats(l) for l in many]
    cont.append([i, f"{q(a):.0f}", f"{st.mean(map(q, b)):.0f}", f"{st.mean(map(q, b)) / q(a):.2f}", int(a["nodes"]), f"{st.mean(x['nodes'] for x in b):.0f}", f"{a['nodes'] / st.mean(x['nodes'] for x in b):.2f}"])
if cont:
    say("## B4. mbnb for 60 s: one copy alone against 8 copies on 8 cores\n")
    table(["instance", "us per iteration, alone", "8 copies", "slowdown", "nodes, alone", "8 copies (mean)", "nodes ratio"], cont)

body = []
for i in C:
    m = next(r for r in pilot if r["instance"] == i and r["solver"] == "mbnb")
    lg = LOGS / f"{i}.mbnb.log"; sb = int(mbnb_stats(lg)["sb"]) if (i, "mbnb") in rows else "-"
    body.append([i, "mbnb", m["nodes"], "1.00", "-", m["wall"], sb, m["status"], m["gap"] + "%"])
    for v, name in (("w1_onetask", "(1) w=1, one task"), ("w1_split", "(2) w=1, split"), ("w1_split14", "(2b) w=1, 14 tasks")):
        if (i, v) in rows:
            r = rows[i, v]; g = re.findall(r"^RESULT.* gap=(\S+)", (LOGS / f"{i}.{v}.log").read_text(errors="replace"), re.M)
            body.append([i, name, r["nodes"], f"{int(r['nodes'] or 0) / int(m['nodes']):.2f}", r["tasks"], r["wall"], brancher(LOGS / f"{i}.{v}.log"), r["status"], (g or ["-"])[-1] + "%"])
    p = [r for r in pilot if r["instance"] == i and r["solver"] != "mbnb"]
    j = lambda k: " / ".join(r[k] for r in p)
    body.append([i, "(3) w=7, pilot, 3 runs", j("nodes"), " / ".join(f"{int(r['nodes']) / int(m['nodes']):.2f}" for r in p), j("tasks"), j("wall"),
                 " / ".join(str(brancher(PILOT / f"logs/{i}.mbnbparmpi.{r['rep']}.log")) for r in p), j("status"), " / ".join(r["gap"] + "%" for r in p)])
say("## C. Tree size\n"); table(["instance", "run", "nodes", "/ mbnb", "tasks", "wall (s)", "SB solves", "status", "gap"], body)
(OUT / "report.md").write_text("\n".join(out)); print("\n".join(out))
