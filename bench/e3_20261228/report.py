#!/usr/bin/env python3
"""Writes report.md: E3 next to the earlier runs. Reads only logs and results.csv files."""
import csv, re
from pathlib import Path
OUT = Path(__file__).resolve().parent; B = OUT.parent; M = B / "measure_20261227"; P = B / "pilot_20261226"
C = ["squfl025-025", "batchs201210m", "slay10m", "netmod_dol2"]
load = lambda d: list(csv.DictReader(open(d / "results.csv")))
e3 = {(r["instance"], r["variant"]): r for r in load(OUT)}; old = {(r["instance"], r["variant"]): r for r in load(M)}; pilot = load(P)


def row(r, log, base):
    t = log.read_text(errors="replace"); g = lambda p: (re.findall(p, t) or [None])[-1]
    sb = sum(map(int, re.findall(r"strBrCalls=(\d+)", t)))
    failed = re.findall(r"Tasks retried / failed : \d+ / (\d+)", t)
    ramp = g(r"ramp_time=(\S+)")
    if ramp is None and (i := g(r"idleFirst=(\S+)")): ramp = f"{float(i):.2f}*"    # wait of the only worker for its first task
    ids = [(int(a), int(n)) for a, n in re.findall(r"^(\d+)\s+\d+\s+(\d+)\s+\d+\s{2,}", t, re.M)]
    return dict(nodes=int(r["nodes"]), x=int(r["nodes"]) / base, wall=float(r["wall"]), tasks=r["tasks"], sb=sb, ramp=ramp or "-",
                status=r["status"], verdict=r["verdict"], gap=g(r"^RESULT.* gap=(\S+)") or (re.findall(r" gap=(\S+)", t) or ["-"])[-1],
                failed=int(failed[-1]) if failed else 0, rampnodes=g(r"ramp_nodes=(\d+)"),
                split=(sum(n for a, n in ids if a < 1000000), sum(n for a, n in ids if a >= 1000000)),
                rsb=g(r"ramp-up brancher: calls=\d+ strBrCalls=(\d+)"), notsent=g(r"bounds not sent=(\d+)"), pcs=g(r"pseudocosts=(\d+)"))


out = []; say = lambda s="": out.append(s)
say("| instance | run | nodes | / mbnb | time (s) | tasks | SB solves | ramp-up (s) | status | failed | gap % | nodes in ramp-up tasks / donated | ramp-up nodes, SB, bounds not sent |"); say("|" + " --- |" * 13)
for i in C:
    m = next(r for r in pilot if r["instance"] == i and r["solver"] == "mbnb"); base = int(m["nodes"])
    sbm = re.findall(r"Ipopt: strong branching calls\s*= (\S+)", (M / f"logs/{i}.mbnb.log").read_text(errors="replace"))[-1]
    say(f"| {i} | mbnb | {base} | 1.00 | {float(m['wall']):.1f} | - | {sbm} | - | {m['status']} | - | 0 | - | - |")
    runs = [("1 task", old.get((i, "w1_onetask")), M / f"logs/{i}.w1_onetask.log"), ("14 tasks, old", old.get((i, "w1_split14")), M / f"logs/{i}.w1_split14.log"),
            ("14 tasks, ramp-up only", e3.get((i, "ramponly_w1x14")), OUT / f"logs/{i}.ramponly_w1x14.log"), ("14 tasks, E3", e3.get((i, "e3_w1x14")), OUT / f"logs/{i}.e3_w1x14.log")]
    runs += [(f"7 workers, old, run {r['rep']}", r, P / f"logs/{i}.mbnbparmpi.{r['rep']}.log") for r in pilot if r["instance"] == i and r["solver"] != "mbnb"]
    runs += [("7 workers, E3", e3.get((i, "e3_w7")), OUT / f"logs/{i}.e3_w7.log")]
    for n, r, log in runs:
        if not r: continue
        k = row(r, log, base)
        say(f"| {i} | {n} | {k['nodes']} | {k['x']:.2f} | {k['wall']:.1f} | {k['tasks']} | {k['sb']} | {k['ramp']} | {k['status']} | {k['failed']} | {k['gap']} | {k['split'][0]} / {k['split'][1]} | {k['rampnodes'] or '-'}, {k['rsb'] or '-'}, {k['notsent'] or '-'} |")
say(); say("SB solves include the master's ramp-up and leave out failed tasks. * = the worker's wait for its first task (old runs have no ramp_time).")
(OUT / "report.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
