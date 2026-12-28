#!/usr/bin/env python3
"""E3 validation: new master ramp-up and master pseudocosts. One run at a time, pinning and
settings of the pilot. Resumable: finished runs are in results.csv and are skipped.
run.py            then: report.py"""
import csv, json, os, signal, subprocess, sys, time
from argparse import Namespace
from pathlib import Path
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent.parent
sys.dont_write_bytecode = True; sys.path.insert(0, str(ROOT / "scripts"))
import bench_mpi as bm, bench_pilot as bp
CPUS = list(range(0, 16, 2)); NL = ROOT / "MINLPLib/minlplib_nl/minlplib/nl"
C = ["squfl025-025", "batchs201210m", "slay10m", "netmod_dol2"]
W1 = {"MPI_TIMING": "1", "MPI_TASKS_PER_WORKER": "14"}       # as in the old 14-task runs
w1 = lambda **e: dict(solver="mbnbparmpi", cpus=CPUS[:2], env=dict(W1, **e))
W7 = dict(solver="mbnbparmpi", cpus=CPUS, env={})            # as in the pilot
RUNS = ([("e3_w1x14", w1(), i) for i in C[:3]] + [("ramponly_w1x14", w1(MPI_NO_MASTER_PC="1"), i) for i in C[:3]] +
        [("e3_w7", W7, i) for i in C] + [("e3_w1x14", w1(), C[3])])
COLS = ["instance", "variant", "status", "verdict", "wall", "obj", "bound", "nodes", "tasks",
        "cpu_s", "other_cores", "pinned", "exit_code", "started", "note"]


def main():
    (OUT / "logs").mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    if any(k.startswith("MPI_") for k in os.environ): sys.exit("unset the MPI_* switches first")
    lib = bm.load_library(ROOT / "MINLPLib/minlplib_sol.txt", ROOT / "MINLPLib/instancedata.csv")
    a = Namespace(bin=ROOT / "buildRelease/bin", time_limit=3600.0, grace=120, tol=1e-4, jobs=1, nlp_engine="ipopt",
                  out=OUT, reps=1, build="", mpi_env="", excluded={}, commit=bp.output_of("git", "describe", "--always", "--dirty"))
    a.build, warn = bm.build_info(a.bin)
    if warn: sys.exit("\n".join(warn))
    a.cpus = CPUS; fixed, info = bp.settings_of(a)
    (OUT / "settings.json").write_text(json.dumps(dict(fixed=fixed, info=info), indent=1) + "\n")
    wrapper = OUT / "pin_rank.sh"
    wrapper.write_text(f'#!/bin/bash\ncpus=({" ".join(map(str, CPUS))})\nexec taskset -c "${{cpus[$OMPI_COMM_WORLD_RANK]}}" "$@"\n'); wrapper.chmod(0o755)
    res = OUT / "results.csv"
    done = {(r["instance"], r["variant"]) for r in bp.load(res)} if res.is_file() else set()
    with open(res, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if f.tell() == 0: w.writeheader()
        for n, (v, how, i) in enumerate(RUNS, 1):
            if (i, v) in done: continue
            s = how["solver"]; a.cpus, a.np = how["cpus"], len(how["cpus"]); a.opts = "--log_level 3" if s == "mbnb" else ""
            os.environ.update(how["env"]); log = OUT / "logs" / f"{i}.{v}.log"; started = time.strftime("%F %T")
            rc, wall, cpu, other, pinned = bp.execute(bp.command(s, NL / f"{i}.nl", a, wrapper), log, a.time_limit + a.grace + bm.KILL_MARGIN, s, a.cpus)
            for k in how["env"]: del os.environ[k]
            r, verdict, note, _ = bp.judge_run(s, rc, wall, log, lib[i], a)
            w.writerow(dict(instance=i, variant=v, status=r["status"], verdict=verdict, wall=f"{wall:.2f}", obj=r["obj"], bound=r["bound"],
                            nodes=r["nodes"], tasks=r.get("tasks", ""), cpu_s=f"{cpu:.1f}", other_cores=f"{other:.2f}", pinned=pinned,
                            exit_code="killed" if rc is None else rc, started=started, note=note)); f.flush()
            print(f"[{n}/{len(RUNS)}] {i} {v} {r['status']} {wall:.1f} s nodes {r['nodes']} {verdict} pinned {pinned} other {other:.2f} {note}", flush=True)
    print("finished", flush=True)


main()
