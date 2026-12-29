#!/usr/bin/env python3
"""Writes report.md: the fallback runs next to the pilot. Reads only logs and results.csv files."""
import csv, re
from pathlib import Path
OUT = Path(__file__).resolve().parent; B = OUT.parent
load = lambda d: list(csv.DictReader(open(B / d / "results.csv")))
new = {(r["instance"], r["variant"]): r for r in load(OUT.name)}
OLD = [("pilot_20261226", load("pilot_20261226")), ("fo7_fix_20261227", load("fo7_fix_20261227"))]
C = ["slay10m", "clay0205m", "stockcycle", "fo7_ar3_1"]
H = ["instance", "run", "status", "time (s)", "objective", "bound", "gap %", "nodes", "failed solves (node + SB)",
     "fallback tried", "fallback ok (node + SB)", "tasks retried / given up", "restoration failed"]
out = ["| " + " | ".join(H) + " |", "|" + " --- |" * len(H)]


def row(i, run, r, log):
    t = log.read_text(errors="replace"); g = lambda k: int(r.get(k) or 0)
    cnt = lambda p: len(re.findall(p, t))
    ob, bo = float(r["obj"]), float(r["bound"]); gap = 100 * max(0, ob - bo) / abs(ob) if abs(ob) < 1e300 else float("nan")
    new = r.get("nlp_fail", "") != ""
    # old logs: Ipopt errors are logged, diverging iterates only if the task then failed
    fail = f"{g('nlp_fail') - g('nlp_fail_sb')} + {g('nlp_fail_sb')}" if new else (f">= {cnt('IpoptEngine: error reported')}")
    ok = f"{g('fb_ok') - g('fb_ok_sb')} + {g('fb_ok_sb')}" if new else "-"
    mpi = "mbnb" not in run
    out.append("| " + " | ".join(map(str, [i, run, r["status"], f"{float(r['wall']):.1f}", f"{ob:.8g}", f"{bo:.8g}", f"{gap:.2f}", r["nodes"], fail,
               g("fb_tried") if new else "-", ok, f"{cnt('TASK FAILED: .*will be retried')} / {cnt('TASK FAILED: .*given up')}" if mpi else "-",
               cnt("restoration failed")])) + " |")


for i in C:
    d, rows = OLD[1] if i == "fo7_ar3_1" else OLD[0]       # the pilot runs of fo7_ar3_1 crashed: use the rerun
    for r in sorted(rows, key=lambda r: (r["solver"] != "mbnb", r["rep"])):
        if r["instance"] == i:
            run = "mbnb, pilot" if r["solver"] == "mbnb" else f"7 workers, pilot {r['rep']}"
            row(i, run, r, B / d / f"logs/{i}.{r['solver']}.{r['rep']}.log")
    for v, name in (("off_w7", "7 workers, new build, fallback off"), ("fallback_w7", "**7 workers, fallback**")):
        if (i, v) in new: row(i, name, new[i, v], OUT / f"logs/{i}.{v}.log")
(OUT / "report.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
