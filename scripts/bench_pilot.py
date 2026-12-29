#!/usr/bin/env python3
"""Pilot benchmark: mbnb (serial) against mbnbparmpi (MPI) on the 8 P-cores.

  scripts/bench_pilot.py run --list bench/pilot_instances.txt --time-limit 3600 --out bench/pilot_X
  scripts/bench_pilot.py summary bench/pilot_X        # also done after every run

mbnbpar (OpenMP) is left out: Ipopt lets only one thread at a time into MUMPS, so its
threads cannot solve NLPs in parallel. A comparison needs a thread-safe linear solver
(HSL). Commit fa44d92 has a version of this script that runs mbnbpar too.

Writes results.csv (one row per run), settings.json, logs/ and summary.md, plus a performance
profile (PNG) if matplotlib is installed.

Cores: one logical CPU on each of the P-cores in --cpus. mbnb gets the first one, mbnbparmpi
one rank per core: 1 master and 7 workers. The binding of every run is read back from /proc while it runs (column "pinned").

Time: "wall" is measured here, around the whole process, for every solver. A run is solved
only if it gave an answer and wall <= --time-limit. "solver_wall" is what the solver printed.

Runs are done one at a time: mbnbparmpi repetition 1 on all instances, then mbnb (one run,
it is deterministic), then the other repetitions. Runs already in results.csv
are skipped, so a stopped batch continues with the same command. The script refuses to
continue if the limit, repetitions, tolerance, cores, solvers (checksum) or MPI_* switches have changed.
"other_cores" is the average number of cores used by other programs during the run.

Verdict per run, with the library checks, tolerance and hang limits of bench_mpi.py:
  MATCH         solved, and agrees with MINLPLib
  INCONCLUSIVE  not solved within the limit, and nothing contradicts MINLPLib
  ERROR         mbnbparmpi is wrong, or either solver crashed or reported an error
  SOLVER_ERROR  mbnb is wrong
  ENGINE_ERROR  mbnbparmpi gave up a task because the engine failed twice
  HANG          the run had to be aborted or killed
"""
import argparse, csv, fcntl, hashlib, json, math, os, re, signal, statistics, subprocess
import sys, threading, time
from pathlib import Path

sys.dont_write_bytecode = True
import bench_mpi as bm

SOLVERS = ("mbnb", "mbnbparmpi")
COLUMNS = ["instance", "class", "solver", "rep", "status", "solved", "verdict", "wall", "solver_wall",
           "obj", "bound", "gap", "nodes", "tasks", "task_retries", "tasks_given_up",
           *bm.FALLBACK_KEYS, "lib_obj", "rel_diff", "cpu_s", "other_cores", "pinned", "exit_code", "started", "commit", "build",
           "mpi_env", "note"]
SHIFT = 10.0                  # seconds, for the shifted geometric mean
OUTLIER = "clay0304m"         # its much smaller parallel tree must not carry the headline


# ---------------------------------------------------------------- running

def threads_of(root, name):
    """{(pid, tid): allowed CPUs} for all threads of processes called name below pid root."""
    parent, comm = {}, {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            stat = Path(f"/proc/{p}/stat").read_text()
        except OSError:
            continue
        comm[int(p)] = stat[stat.index("(") + 1:stat.rindex(")")]
        parent[int(p)] = int(stat[stat.rindex(")") + 2:].split()[1])
    found = {}
    for p in parent:
        q = p
        while q and q != root:
            q = parent.get(q, 0)
        if q != root or comm[p] != name[:15]:
            continue
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                text = Path(f"/proc/{p}/task/{t}/status").read_text()
                found[p, int(t)] = re.search(r"Cpus_allowed_list:\s*(\S+)", text).group(1)
        except (OSError, AttributeError):
            continue
    return found


def binding(solver, threads, cpus):
    """The CPUs used if the threads are bound as intended, else ''."""
    want = [str(c) for c in (cpus[:1] if solver == "mbnb" else cpus)]
    processes = {}                                # one CPU per process, helper threads included
    for (p, _), c in threads.items():
        processes.setdefault(p, set()).add(c)
    got = [c for s in processes.values() for c in s]
    return " ".join(want) if sorted(got) == sorted(want) else ""


def busy_seconds():
    f = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    return (sum(f) - f[3] - f[4]) / os.sysconf("SC_CLK_TCK")          # without idle and iowait


def execute(cmd, log, hard_limit, solver, cpus):
    """Run cmd. Returns exit code (None if killed), wall, CPU seconds, other load, binding."""
    seen = {"ok": "", "last": {}}
    done = threading.Event()

    def watch(pid):
        while not seen["ok"] and not done.wait(0.1):
            t = threads_of(pid, solver)
            if t:
                seen["last"], seen["ok"] = t, binding(solver, t, cpus)

    def stop(p):
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, None)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
            try:
                return p.wait(wait)
            except subprocess.TimeoutExpired:
                pass

    with open(log, "w") as f:
        f.write("# " + bm.shlex.join(map(str, cmd)) + "\n")
        f.flush()
        before, busy, start = os.times(), busy_seconds(), time.monotonic()
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        w = threading.Thread(target=watch, args=(p.pid,), daemon=True)
        w.start()
        try:
            rc = p.wait(timeout=hard_limit)
        except subprocess.TimeoutExpired:
            stop(p)
            rc = None
        finally:                                  # e.g. this script was stopped
            if p.poll() is None:
                stop(p)
            wall = time.monotonic() - start
            done.set()
            w.join()
    after = os.times()
    cpu = after.children_user + after.children_system - before.children_user - before.children_system
    other = max(0.0, busy_seconds() - busy - cpu) / max(wall, 0.01)
    cpus_seen = sorted(set(seen["last"].values()))
    pinned = seen["ok"] or ("BAD: " + " ".join(cpus_seen) if cpus_seen else "not seen")
    return rc, wall, cpu, other, pinned


def command(solver, nl, a, wrapper):
    if solver == "mbnb":
        return ["taskset", "-c", str(a.cpus[0])] + bm.mbnb_cmd(nl, a)
    a.mpirun_args = f"--bind-to none {bm.shlex.quote(str(wrapper))}"
    return bm.mpi_cmd(nl, a)


def verdict_of(solver, r, ref, tol):
    """Returns (verdict, reason) for one run, before late answers are turned into TIME_LIMIT."""
    engine_error = r["status"] == "ERROR" and r.get("engine_error", False)
    if r["status"] == "ERROR" and not engine_error:
        return "ERROR", ""
    # The bound and objective of a hung run, or after an engine error, must still be valid.
    x = dict(r, status="TIME_LIMIT") if engine_error or r["status"] == "HANG" else r
    why = bm.contradiction(x, ref, tol)
    if why:
        return ("ERROR" if solver == "mbnbparmpi" else "SOLVER_ERROR"), why
    if r["status"] == "HANG":
        return "HANG", ""
    if engine_error:
        return "ENGINE_ERROR", ""
    return ("MATCH" if r["status"] in bm.SOLVED else "INCONCLUSIVE"), ""


def gap_percent(obj, bound):
    """Same definition for every solver: |obj - bound| / |obj|, in percent."""
    if not math.isfinite(obj) or not math.isfinite(bound):
        return math.inf
    return 0.0 if obj == bound else 100 * abs(obj - bound) / max(abs(obj), 1e-10)


def judge_run(solver, rc, wall, log, ref, a):
    """Reads the log of one run. Returns (result, verdict, note, the solver's own wall time)."""
    if solver == "mbnbparmpi":
        r, note = bm.read_mpi(rc, wall, log, a)
    else:
        r, note = bm.read_mbnb(rc, wall, log, a)
    verdict, why = verdict_of(solver, r, ref, a.tol)
    solver_wall, r["wall"] = r["wall"], wall
    late = bm.enforce_limit(solver, r, a.time_limit)
    if late and verdict == "MATCH":
        verdict = "INCONCLUSIVE"
    return r, verdict, "; ".join(x for x in (why, note, late) if x), solver_wall


def is_solved(r, verdict):
    return int(r["status"] in bm.SOLVED and verdict == "MATCH")


def one_run(solver, nl, cls, rep, a, wrapper):
    log = a.out / "logs" / f"{nl.stem}.{solver}.{rep}.log"
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    rc, wall, cpu, other, pinned = execute(command(solver, nl, a, wrapper), log,
                                           a.time_limit + a.grace + bm.KILL_MARGIN, solver, a.cpus)
    ref = a.library[nl.stem]
    r, verdict, note, solver_wall = judge_run(solver, rc, wall, log, ref, a)
    text = log.read_text(errors="replace")
    obj, bound, lib = float(r["obj"]), float(r["bound"]), ref["primal"]
    return {
        "instance": nl.stem, "class": cls, "solver": solver, "rep": rep, "status": r["status"],
        "solved": is_solved(r, verdict), "verdict": verdict,
        "wall": f"{wall:.2f}", "solver_wall": solver_wall, "obj": r["obj"], "bound": r["bound"],
        "gap": f"{gap_percent(obj, bound):.4f}", "nodes": r["nodes"], "tasks": r.get("tasks", ""),
        "task_retries": len(re.findall(r"TASK FAILED: .*will be retried", text)) if solver == "mbnbparmpi" else "",
        "tasks_given_up": len(re.findall(r"TASK FAILED: .*given up", text)) if solver == "mbnbparmpi" else "",
        **{k: r.get(k, "") for k in bm.FALLBACK_KEYS},
        "lib_obj": lib, "rel_diff": f"{(obj - lib) / max(abs(lib), 1e-10):.2e}" if math.isfinite(obj) else "",
        "cpu_s": f"{cpu:.1f}", "other_cores": f"{other:.2f}", "pinned": pinned,
        "exit_code": "killed" if rc is None else rc, "started": started, "commit": a.commit,
        "build": a.build, "mpi_env": a.mpi_env, "note": note}


def output_of(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=bm.ROOT).stdout.strip()


def settings_of(a):
    """What must not change within one batch, and what is only recorded."""
    files = [a.bin / s for s in SOLVERS] + sorted((a.bin.parent / "lib").glob("libminotaur*.so"))
    fixed = dict(time_limit=a.time_limit, reps=a.reps, grace=a.grace, tol=a.tol, cpus=a.cpus, build=a.build,
                 mpi_env=a.mpi_env, engine=a.nlp_engine,
                 sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files})
    cpu = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text()).group(1)
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    info = dict(excluded=a.excluded, commit=a.commit, cpu=cpu, kernel=os.uname().release,
                governor=governor.read_text().strip() if governor.is_file() else "",
                open_mpi=output_of("mpirun", "--version").split("\n")[0])
    return fixed, info


def find(a):
    """[(path, class)] from the list file, checked against the selection rule we can check."""
    out, a.excluded = [], {}
    for line in Path(a.list).read_text().splitlines():
        name, _, cls = line.partition("#")
        if not name.strip() or (a.only and name.strip() not in a.only):
            continue
        if cls.strip().startswith("excluded:"):
            a.excluded[name.strip()] = cls.partition(":")[2].strip()
            continue
        nl = a.nl_dir / f"{name.strip()}.nl"
        if not nl.is_file():
            sys.exit(f"instance not found: {nl}")
        ref = a.library.get(nl.stem)
        if not ref or ref["convex"] != "yes" or not math.isfinite(ref["primal"]):
            sys.exit(f"{nl.stem}: not convex, or no value in MINLPLib")
        out.append((nl.resolve(), cls.strip() or "unclassified"))
    if len(out) < len(a.only or []):
        sys.exit("--only names an instance that is not in the list")
    return out


def run_batch(a):
    a.jobs, a.opts, a.np, a.nlp_engine = 1, "", len(a.cpus), "ipopt"
    a.library = bm.load_library(bm.ROOT / "MINLPLib/minlplib_sol.txt", bm.ROOT / "MINLPLib/instancedata.csv")
    instances = find(a)
    cores = {c: Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text() for c in a.cpus}
    if len(set(cores.values())) < len(a.cpus):
        sys.exit("--cpus has two hardware threads of the same core")
    a.build, warnings = bm.build_info(a.bin)
    if warnings:
        sys.exit("\n".join(warnings))
    a.commit = output_of("git", "describe", "--always", "--dirty", "--exclude", "*")
    a.mpi_env = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items())
                         if k.startswith("MPI_")) or "none"
    if Path("ipopt.opt").exists():
        sys.exit("ipopt.opt in this folder would change the Ipopt settings")

    (a.out / "logs").mkdir(parents=True, exist_ok=True)
    lock = open(a.out / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"another batch is writing to {a.out}")
    fixed, info = settings_of(a)
    settings = a.out / "settings.json"
    if settings.is_file():
        old = json.loads(settings.read_text())["fixed"]
        changed = [k for k in fixed if old.get(k) != fixed[k]]
        if changed:
            sys.exit(f"{settings} was made with other settings: {', '.join(changed)}")
    else:
        settings.write_text(json.dumps(dict(fixed=fixed, info=info), indent=1) + "\n")

    wrapper = a.out.resolve() / "pin_rank.sh"
    wrapper.write_text("#!/bin/bash\n# One CPU per MPI rank; rank 0 is the master.\n"
                       f"cpus=({' '.join(map(str, a.cpus))})\n"
                       'exec taskset -c "${cpus[$OMPI_COMM_WORLD_RANK]}" "$@"\n')
    wrapper.chmod(0o755)
    results = a.out / "results.csv"
    done = {(r["instance"], r["solver"], int(r["rep"])) for r in load(results)} if results.is_file() else set()
    order = [("mbnbparmpi", 1), ("mbnb", 1)] + [("mbnbparmpi", k) for k in range(2, a.reps + 1)]
    todo = [(s, nl, cls, rep) for s, rep in order for nl, cls in instances if (nl.stem, s, rep) not in done]
    print(f"{len(todo)} runs to do, {len(done)} already in {results}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    with open(results, "a", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        if f.tell() == 0:
            w.writeheader()
        for i, (s, nl, cls, rep) in enumerate(todo, 1):
            r = one_run(s, nl, cls, rep, a, wrapper)
            w.writerow(r)
            f.flush()
            os.fsync(f.fileno())
            print(f"[{i}/{len(todo)}] {nl.stem:<24} {s:<11} #{rep} {r['status']:<11} {r['wall']:>8} s "
                  f"obj {r['obj']} nodes {r['nodes']} {r['verdict']} pinned: {r['pinned']} "
                  f"other load {r['other_cores']}" + (f" ({r['note']})" if r["note"] else ""), flush=True)
            try:
                summarize(a.out)
            except Exception as e:                # never lose the batch over a report
                print(f"summary failed: {e!r}", flush=True)
    print(f"batch finished, see {a.out / 'summary.md'}", flush=True)


def rejudge(a):
    """Reads all logs of a finished batch again with the present rules, and updates the
    verdicts in results.csv. Prints what changed; the first results.csv is kept."""
    results = a.out / "results.csv"
    rows, fixed = load(results), json.loads((a.out / "settings.json").read_text())["fixed"]
    a.time_limit, a.tol, a.np = fixed["time_limit"], fixed["tol"], len(fixed["cpus"])
    library = bm.load_library(bm.ROOT / "MINLPLib/minlplib_sol.txt", bm.ROOT / "MINLPLib/instancedata.csv")
    changed = 0
    for row in rows:
        rc = None if row["exit_code"] == "killed" else int(row["exit_code"])
        log = a.out / "logs" / f"{row['instance']}.{row['solver']}.{row['rep']}.log"
        r, verdict, note, _ = judge_run(row["solver"], rc, float(row["wall"]), log, library[row["instance"]], a)
        new = dict(status=r["status"], verdict=verdict, solved=str(is_solved(r, verdict)), note=note)
        diff = [f"{k} {row[k]} -> {v}" for k, v in new.items() if row[k] != v]
        if diff:
            changed += 1
            print(f"{row['instance']} {row['solver']} #{row['rep']}: {'; '.join(diff)}")
            row.update(new)
    print(f"{changed} of {len(rows)} runs changed")
    if changed:
        old = a.out / "results_before_rejudge.csv"
        if not old.exists():
            old.write_bytes(results.read_bytes())
        with open(results, "w", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            w.writerows(rows)
    summarize(a.out)


# ---------------------------------------------------------------- summary

def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def shifted_geomean(times):
    return math.exp(statistics.fmean(math.log(t + SHIFT) for t in times)) - SHIFT


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows]) + "\n"


def collect(rows, limit):
    """{instance: {solver: dict}}. An instance counts as solved if most of its runs are;
    unsolved runs enter the median time with the time limit."""
    data = {}
    for r in rows:
        data.setdefault(r["instance"], {"class": r["class"]}).setdefault(r["solver"], []).append(r)
    for d in data.values():
        for s in SOLVERS:
            runs = d.get(s)
            if not runs:
                continue
            times = [float(r["wall"]) if r["solved"] == "1" else limit for r in runs]
            nodes = [int(r["nodes"]) for r in runs if r["nodes"] and r["solved"] == "1"]
            k = sum(r["solved"] == "1" for r in runs)
            d[s] = dict(runs=runs, k=k, n=len(runs), solved=2 * k > len(runs), time=statistics.median(times),
                        lo=min(times), hi=max(times), verdicts=", ".join(sorted({r["verdict"] for r in runs})),
                        tasks=[int(r["tasks"]) for r in runs if r["tasks"]], nodes=statistics.median(nodes) if nodes else None,
                        gap=statistics.median([float(r["gap"]) for r in runs]))
    return data


def averages(data, names):
    """Rows (label, count, one value per solver) of the shifted geometric means."""
    solved = [i for i in names if all(data[i][s]["solved"] for s in SOLVERS)]
    out = []
    for label, sel in (("all instances", names), (f"all, without {OUTLIER}", [i for i in names if i != OUTLIER]),
                       ("solved by both", solved),
                       (f"solved by both, without {OUTLIER}", [i for i in solved if i != OUTLIER])):
        if sel:
            out.append([label, len(sel)] + [f"{shifted_geomean([data[i][s]['time'] for i in sel]):.1f}" for s in SOLVERS])
    return out


def seconds(x, limit):
    return f"{x['time']:.1f}" if x["solved"] else f"> {limit:g}"


def node_ratio(d):
    """Nodes of mbnbparmpi / nodes of mbnb, or None unless both solved the instance."""
    s, m = d["mbnb"], d["mbnbparmpi"]
    return m["nodes"] / s["nodes"] if s["solved"] and m["solved"] and s["nodes"] else None


def found_not_proven(r, tol):
    """The run has the library's optimal value, but no proof: stopped by the time limit, or
    tasks lost to engine failures. Not solved, but not a wrong answer or a crash either."""
    return (r["verdict"] in ("INCONCLUSIVE", "ENGINE_ERROR") and
            abs(float(r["obj"]) - float(r["lib_obj"])) <= bm.slack(tol, float(r["obj"]), float(r["lib_obj"])))


def outcome_counts(rows, tol):
    """[solved, optimal value found but not proven, no optimal value, error] for these runs."""
    k = [0, 0, 0, 0]
    for r in rows:
        k[0 if r["solved"] == "1" else 1 if found_not_proven(r, tol) else
          2 if r["verdict"] in ("INCONCLUSIVE", "ENGINE_ERROR") else 3] += 1
    return k


def engine_prunes(out, r):
    """Nodes that mbnb pruned as infeasible because the engine reported an error there."""
    log = out / "logs" / f"{r['instance']}.mbnb.{r['rep']}.log"
    return len(re.findall(r"engine reports error, pruning node", log.read_text(errors="replace")))


HEAD = ["instance", "class", "mbnb (s)", "mpi median (s)", "mpi min - max (s)", "mpi runs solved", "speedup",
        "node ratio", "tasks (median)", "gap at timeout, mbnb", "gap at timeout, mpi", "verdict mbnb", "verdict mpi"]


def instance_rows(data, names, limit):
    rows = []
    for i in names:
        s, m, ratio = data[i]["mbnb"], data[i]["mbnbparmpi"], node_ratio(data[i])
        speed = f"{s['time'] / m['time']:.2f}" if s["solved"] or m["solved"] else "-"
        speed = (">= " if not s["solved"] else "<= " if not m["solved"] else "") + speed if speed != "-" else speed
        rows.append([i, data[i]["class"], seconds(s, limit), seconds(m, limit),
                     f"{m['lo']:.1f} - {m['hi']:.1f}" if m["n"] > 1 else "-", f"{m['k']}/{m['n']}", speed,
                     f"{ratio:.2f}" if ratio is not None else "-",
                     f"{statistics.median(m['tasks']):g}" if m["tasks"] else "-",
                     *("-" if x["solved"] else f"{x['gap']:.2f}%" for x in (s, m)), s["verdicts"], m["verdicts"]])
    return rows


def profile_plot(data, names, path):
    """Performance profile (Dolan and More) of the median wall time. False without matplotlib."""
    try:
        import matplotlib
    except ImportError:
        return False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ratios = {s: [] for s in SOLVERS}
    for i in names:
        best = min((data[i][s]["time"] for s in SOLVERS if data[i][s]["solved"]), default=None)
        for s in SOLVERS:
            if data[i][s]["solved"]:
                ratios[s].append(data[i][s]["time"] / best)
    top = max([2.0] + [r for v in ratios.values() for r in v]) * 1.15
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
    ends = {}                                     # height at the right end: solvers
    for s, color, style in zip(SOLVERS, ("#257de0", "#f47230"), ("-", "--")):
        v = sorted(ratios[s])
        y = [sum(r <= x for r in v) / len(names) for x in [1.0, *v, top]]
        ax.step([1.0, *v, top], y, where="post", color=color, lw=2, ls=style, label=s)
        ends.setdefault(y[-1], []).append(s)
    for y, tied in ends.items():
        ax.text(top ** 1.02, y, "\n".join(tied), va="center", fontsize=9, color="#191919")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
    ax.set(xlim=(1, top), ylim=(0, 1.03))
    ax.set_xlabel("wall time / fastest solver's wall time on the instance (log scale)", color="#666666")
    ax.set_ylabel("fraction of instances solved", color="#666666")
    ax.set_title(f"Performance profile, {len(names)} instances, median of repetitions", loc="left", fontsize=11, color="#191919")
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9)
    fig.savefig(path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return True


def summarize(out):
    rows = load(out / "results.csv")
    st = json.loads((out / "settings.json").read_text())
    fixed, info, limit = st["fixed"], st["info"], st["fixed"]["time_limit"]
    data = collect(rows, limit)
    ready = [i for i in data if all(s in data[i] for s in SOLVERS)]
    names = [i for i in ready if data[i]["class"] != "reference"]
    refs = [i for i in ready if data[i]["class"] == "reference"]
    commits = sorted({r["commit"] for r in rows})
    text = [f"# Pilot benchmark: mbnb against mbnbparmpi\n\n{len(names)} instances in the aggregates, "
            f"time limit {limit:g} s, {len(rows)} runs. Commit {', '.join(commits)}, {fixed['build']} build, "
            f"{info['cpu']}, {info['open_mpi']}, MPI_* switches: {fixed['mpi_env']}, CPUs {fixed['cpus']}.\n\n"
            "Times are wall times measured around the whole process. Repetitions are summarised by their median; "
            "an unsolved run counts with the time limit. An instance counts as solved if most of its runs "
            "finished within the limit with the right answer.\n"]
    if len(ready) < len(data):
        text.append(f"\n**Incomplete:** {', '.join(i for i in data if i not in ready)} left out, no result yet for every solver.\n")
    if names:
        ratios = [q for q in (node_ratio(data[i]) for i in names) if q is not None]
        text += ["\n## Solved instances\n\n", table(["", *SOLVERS], [
            ["instances solved", *(f"{sum(data[i][s]['solved'] for i in names)} of {len(names)}" for s in SOLVERS)],
            ["runs solved", *(f"{sum(data[i][s]['k'] for i in names)} of {sum(data[i][s]['n'] for i in names)}" for s in SOLVERS)]]),
            "\n## Outcome of all runs\n\n",
            table(["solver", "solved", "optimal value found, not proven", "optimal value not found", "error, crash or hang"],
                  [[s, *outcome_counts([r for i in names for r in data[i][s]["runs"]], fixed["tol"])] for s in SOLVERS]),
            f"\n## Wall time, shifted geometric mean (s, shift {SHIFT:g} s)\n\n",
            table(["", "instances", *SOLVERS], averages(data, names)),
            f"\n## Node ratio (mbnbparmpi / mbnb)\n\nOf the {len(ratios)} instances solved by both, "
            f"{sum(q < 0.5 for q in ratios)} have a ratio below 0.5 and {sum(q < 1 for q in ratios)} below 1. A ratio "
            "far below 1 means that a smaller tree, not only parallel work, gave the speedup.\n",
            "\n## Performance profile\n\n"]
        text.append("![performance profile](profile.png)\n" if profile_plot(data, names, out / "profile.png")
                    else "Not drawn: matplotlib is not installed.\n")
    note = ("\nmpi = mbnbparmpi. Speedup = mbnb time / mpi median time; >= or <= if one of them timed out. Gap = "
            "|objective - bound| / |objective|, median of the repetitions; inf = no solution or no bound yet.\n")
    if names:
        text += ["\n## Per instance\n\n", table(HEAD, instance_rows(data, names, limit)), note]
    if refs:
        text += ["\n## Reference instance, not in any aggregate\n\nLinear after presolve: both solvers use the LP engine, not Ipopt.\n\n",
                 table(HEAD, instance_rows(data, refs, limit))]
    found = [r for r in rows if found_not_proven(r, fixed["tol"])]
    text += ["\n## Optimal value found, not proven\n\nThe objective agrees with MINLPLib, but the run did not prove it. These runs "
             "count as unsolved above. They are neither wrong answers nor crashes.\n\n",
             table(["instance", "solver", "rep", "why", "wall (s)", "gap", "failed tasks", "tasks"],
                   [[r["instance"], r["solver"], r["rep"], "time limit" if r["verdict"] == "INCONCLUSIVE" else "engine failures",
                     r["wall"], r["gap"] + "%", r["tasks_given_up"] or "-", r["tasks"] or "-"] for r in found]) if found else "None.\n"]
    pruned = [(r["instance"], n) for r in rows if r["solver"] == "mbnb" for n in [engine_prunes(out, r)] if n]
    text += ["\n## Nodes mbnb pruned after an engine error\n\nmbnb treats such a node as infeasible, without a proof, and may still "
             "report OPTIMAL. mbnbparmpi gives up the task instead.\n\n",
             table(["instance", "nodes"], pruned) if pruned else "None.\n"]
    other = [r for r in rows if r["verdict"] != "MATCH"]
    text += ["\n## Runs that are not MATCH\n\n",
             table(["instance", "solver", "rep", "status", "verdict", "gap", "task retries", "reason"],
                   [[r["instance"], r["solver"], r["rep"], r["status"], r["verdict"], r["gap"] + "%", r["task_retries"] or "-",
                     r["note"] or "time limit"] for r in other]) if other else "None.\n"]
    retried = [r for r in rows if r["task_retries"] not in ("", "0")]
    text += ["\n## Runs with retried tasks (engine errors)\n\n",
             table(["instance", "rep", "retries", "given up", "status"], [[r["instance"], r["rep"], r["task_retries"], r["tasks_given_up"], r["status"]]
                                                                         for r in retried]) if retried else "None.\n"]
    odd = [f"- {r['instance']} {r['solver']} #{r['rep']}: pinned {r['pinned']}, other programs used {r['other_cores']} cores\n"
           for r in rows if not r["pinned"][:1].isdigit() or float(r["other_cores"]) > 0.5]
    if info["excluded"]:
        text += ["\n## Excluded instances\n\n", table(["instance", "reason"], info["excluded"].items())]
    text += ["\n## Runs with a doubtful setting\n\nBinding not confirmed, or other programs used more than 0.5 cores.\n\n",
             *(odd or ["None.\n"])]
    (out / "summary.md").write_text("".join(text))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run", help="run the batch, or continue it")
    r.add_argument("--list", required=True, help="instance names, with the class after #")
    r.add_argument("--only", nargs="+", help="use only these instances of the list")
    r.add_argument("--time-limit", type=float, required=True, help="seconds, the same for every solver")
    r.add_argument("--reps", type=int, default=3, help="runs of mbnbparmpi; mbnb has 1 (default 3)")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--cpus", type=lambda s: [int(x) for x in s.split(",")], default=list(range(0, 16, 2)),
                   help="one logical CPU per core (default 0,2,...,14: the 8 P-cores)")
    r.add_argument("--tol", type=float, default=1e-4, help="see bench_mpi.py")
    r.add_argument("--grace", type=float, default=120, help="see bench_mpi.py")
    r.add_argument("--bin", type=Path, default=bm.ROOT / "buildRelease/bin")
    r.add_argument("--nl-dir", type=Path, default=bm.ROOT / "MINLPLib/minlplib_nl/minlplib/nl")
    s = sub.add_parser("summary", help="write summary.md again")
    s.add_argument("out", type=Path)
    j = sub.add_parser("rejudge", help="apply the present verdict rules to the logs of a finished batch")
    j.add_argument("out", type=Path)
    a = p.parse_args()
    if a.what == "rejudge":
        rejudge(a)
        print(a.out / "summary.md")
    elif a.what == "summary":
        summarize(a.out)
        print(a.out / "summary.md")
    else:
        run_batch(a)


if __name__ == "__main__":
    main()
