#!/usr/bin/env python3
"""Run mbnbparmpi and serial mbnb on a list of instances, collect the results in a
CSV and check both against the values in the MINLPLib solution file.

  scripts/bench_mpi.py --np 5 --time-limit 600 ex1223 m7_ar2_1
  scripts/bench_mpi.py --np 9 --time-limit 3600 --list convex.txt

An instance is a name looked up in --nl-dir, or a path to a .nl file. A list file
has one instance per line; text after # is ignored. MPI_* switches set in the
environment (e.g. MPI_NO_DONATE=1) are passed on to all ranks.

Both solvers use the same NLP engine, Ipopt unless --nlp-engine says otherwise. By
default mbnb and mbnbparmpi would use filter-sqp but mbnbpar Ipopt, and mbnb would
solve QPs with bqpd, hence --qp_engine None. Problems that are linear after presolve
go to the LP engine in every solver.

Time: a run counts as solved only if it finished within --time-limit, in wall time from
the start of the solver. A later finish is listed as TIME_LIMIT, whatever the solver
printed, with a note. This matters because the solvers stop only between nodes, and mbnb
compares the limit with its CPU time. Late answers are still checked for correctness.

Hangs: mbnbparmpi aborts itself --grace seconds after the limit if a worker does not
answer, and reports HANG. As a backstop, the script kills any run 30 s after that, and
records HANG too. --grace must be longer than the slowest node.

Timings are only valid with a Release build. The script warns about any other build, and
if a source file is newer than the solver. The CSV column "build" has the build type.

Verdict per instance:
  MATCH         both solvers finished with the right status and objective
  ERROR         only mbnbparmpi is wrong: our bug. Also any crash or reported
                error of either solver.
  HANG          a run had to be aborted or killed. The exit code is 1 only if it was
                mbnbparmpi. Contradictions found in its output take precedence.
  ENGINE_ERROR  mbnbparmpi reports ERROR only because the engine failed twice in the same
                task: an engine error in a node, or Ipopt's "diverging iterates"
                (ProvenUnbounded) with a point that leaves nothing to branch on. mbnb
                silently prunes a node with an engine error as infeasible and may report
                OPTIMAL: ours checks more strictly, this is not a wrong answer. If the
                engine claims an optimal point there instead, the verdict stays ERROR.
                Listed separately, does not change the exit code.
  SOLVER_ERROR  mbnb is wrong, alone or together with mbnbparmpi: a bug in Minotaur
                itself, e.g. nemhaus. Flagged, but does not change the exit code.
  MISMATCH      the two differ and the library cannot say which one is wrong
  NONCONVEX     something differs, but the instance is nonconvex, so local NLP
                solutions make wrong answers expected. Not flagged.
  UNKNOWN       same, but MINLPLib does not say whether the instance is convex
  INCONCLUSIVE  a run was not solved within the limit and nothing is contradicted
The exit code is 1 if any verdict is MISMATCH or ERROR or mbnbparmpi hung, else 0. The column "wrong" says
which solver is wrong (mpi, mbnb or both).

Convex instances are checked against the library at any node count. On other instances
a wrong answer counts only if it came from presolve alone (0 nodes): presolve uses no
local NLP solutions, so nonconvexity is no excuse.

Tolerance: two values v and w agree if |v - w| <= max(1e-4, tol * max(|v|, |w|)), with
--tol 1e-4 by default. This is the usual relative gap of MINLP benchmarks. Minotaur itself
stops at gap 0, but Ipopt accepts small constraint violations, so an objective can lie
slightly below the true optimum (p_ball_15b_5p_2d_m: by 1.7e-4). Use a smaller --tol to look
for small engine errors.

"Wrong" means: worse than the best known objective or better than the library's dual
bound (beyond the tolerance), or a status that contradicts them. A time-limited run is wrong
only if its objective or bound is impossible. Instances that are not in MINLPLib, such
as hand-written .nl files, are compared with mbnb and flagged if the two disagree.

Library data: MINLPLib/minlplib_sol.txt and MINLPLib/instancedata.csv, from
https://www.minlplib.org/minlplib.solu and https://www.minlplib.org/instancedata.csv
"""
import argparse, csv, math, os, re, shlex, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_KEYS = ["np", "status", "obj", "bound", "gap", "nodes", "tasks", "wall"]
# Failed NLP solves, second tries with the fallback options, and how many of those worked;
# _sb = the strong-branching part. Empty for logs from before 2026-12-28.
FALLBACK_KEYS = ["nlp_fail", "fb_tried", "fb_ok", "nlp_fail_sb", "fb_ok_sb"]
COLUMNS = (["instance", "engine", "build"] + RESULT_KEYS + FALLBACK_KEYS +
           ["mbnb_status", "mbnb_obj", "mbnb_bound", "mbnb_nodes", "mbnb_wall",
            "speedup", "convex", "lib_obj", "lib_bound", "wrong", "verdict", "note"])
KILL_MARGIN = 30      # seconds the script waits beyond --grace, for mbnbparmpi's own abort
SOLVED = ("OPTIMAL", "INFEASIBLE", "UNBOUNDED")
MBNB_STATUS = {
    "Optimal solution found": "OPTIMAL",
    "Reached limit on gap": "OPTIMAL",
    "Detected infeasibility": "INFEASIBLE",
    "Detected unboundedness of relaxation": "UNBOUNDED",
    "Reached time limit": "TIME_LIMIT",
}


def run(cmd, log, hard_limit):
    """Run cmd with its output in log. Returns (exit code or None if killed, seconds)."""
    start = time.time()
    with open(log, "w") as f:
        f.write("# " + shlex.join(map(str, cmd)) + "\n")
        f.flush()
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            rc = p.wait(timeout=hard_limit)
        except subprocess.TimeoutExpired:
            rc = None
            os.killpg(p.pid, signal.SIGTERM)       # mpirun then stops its ranks
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
    return rc, time.time() - start


def exit_note(rc):
    return "killed at the hard limit" if rc is None else f"exit code {rc}"


def last(pattern, text, default=None):
    found = re.findall(pattern, text)
    return found[-1] if found else default


def engine_opts(a):
    return ["--nlp_engine", a.nlp_engine, "--qp_engine", "None"]


ENGINE_FAILURES = {
    "engine error in a node",
    "infeasible point with nothing to branch on (engine status: ProvenUnbounded)",
}


def only_engine_errors(text, given_up):
    """True if every failure of the tasks given up was the engine's fault."""
    why = [re.findall(rf"\b{t} failed: (.*)", text) for t in given_up]
    return all(w and set(w) <= ENGINE_FAILURES for w in why)


def mpi_cmd(nl, a):
    env_flags = [x for v in sorted(os.environ) if v.startswith("MPI_") and v != "MPI_HANG_GRACE"
                 for x in ("-x", v)] + ["-x", f"MPI_HANG_GRACE={a.grace:g}"]
    bind = ["--bind-to", "none"] if a.jobs > 1 else []    # else jobs share the same cores
    return (["mpirun", "-np", str(a.np)] + bind + env_flags + shlex.split(a.mpirun_args) +
           [str(a.bin / "mbnbparmpi"), "--time_limit", str(a.time_limit)] +
           engine_opts(a) + shlex.split(a.opts) + [str(nl)])


def read_mpi(rc, secs, log, a):
    """Result of an mbnbparmpi run from its log. Returns (result, note)."""
    line = last(r"RESULT (instance=.*)", log.read_text(errors="replace"))
    r = dict(f.split("=", 1) for f in line.split() if "=" in f) if line else {}
    note = ""
    if rc is not None and r.get("status") == "HANG":
        note = "mpi: aborted, " + last(r"\[Master\] HANG: (.*)", log.read_text(errors="replace"), "?")
    elif rc is None or any(k not in r for k in RESULT_KEYS):
        r = dict(np=a.np, status="HANG" if rc is None else "ERROR", obj="nan", bound="nan", gap="nan",
                 nodes="", tasks="", wall=f"{secs:.2f}")
        note = f"mpi: {exit_note(rc)}" if rc is None else f"mpi: no RESULT line, {exit_note(rc)}"
    elif rc != 0:
        note = f"mpi: {exit_note(rc)} after the RESULT line"
        r["status"] = "ERROR"
    elif r["status"] == "ERROR":
        text = log.read_text(errors="replace")
        note = "mpi: " + last(r"RESULT status=ERROR because: (.*)", text, "?")
        given_up = re.findall(r"TASK FAILED: (task \d+) .* given up", text)
        if given_up:
            note += f", {len(given_up)} failed twice (first: {given_up[0]})"
            r["engine_error"] = only_engine_errors(text, given_up)
    return r, note


def mbnb_cmd(nl, a):
    return ([str(a.bin / "mbnb"), "--time_limit", str(a.time_limit)] +
            engine_opts(a) + shlex.split(a.opts) + [str(nl)])


def read_mbnb(rc, secs, log, a, solver="mbnb", me="mbnb"):
    """Result of an mbnb run from its log. Returns (result, note). mbnbpar prints the same
    lines, with me = "BnbPar" as prefix."""
    text = log.read_text(errors="replace")
    sense = -1.0 if "objective sense: maximize" in text else 1.0
    status = last(r"status of (?:branch-and-bound|presolve)\s*[=:]\s*(.*\S)", text)
    r = dict(status=MBNB_STATUS.get(status, "ERROR"), obj="nan", bound="nan",
             nodes=last(r"nodes processed\s*=\s*(\d+)", text, "0"),
             wall=last(r"wall time used \(s\) = (\S+)", text, f"{secs:.2f}"), sense=sense)
    note = ""
    if rc is None:
        return dict(r, status="HANG", wall=f"{secs:.2f}"), f"{solver}: {exit_note(rc)}"
    if status is None and rc == 0 and secs >= a.time_limit:
        r["status"] = "TIME_LIMIT"       # mbnb stops silently if the limit hits in presolve
    elif r["status"] == "ERROR" or rc != 0:
        r["status"] = "ERROR"
        note = f"{solver}: {status or 'no status'}, {exit_note(rc)}"
    obj = last(rf"{me}: best solution value = (\S+)", text)
    if obj is not None:
        r["obj"] = obj
        r["bound"] = last(r"best bound estimate from remaining nodes = (\S+)", text, "nan")
    elif r["status"] == "OPTIMAL":       # solved in presolve: value of the minimisation form
        obj = last(r"best solution value: (\S+)", text, "nan")
        r["obj"] = str(sense * float(obj))
    if r["status"] == "OPTIMAL":
        r["bound"] = r["obj"]            # mbnb prints inf once its tree is empty
        if sense * float(r["obj"]) < -1e19:
            r["status"] = "UNBOUNDED"    # mbnb calls an unbounded ray "optimal"
    return r, note


def enforce_limit(name, r, limit):
    """Turn an answer that came after the limit into TIME_LIMIT. Returns a note."""
    if r["status"] not in SOLVED or float(r["wall"]) <= limit:
        return ""
    note = f"{name}: {r['status']} only after the limit"
    r["status"] = "TIME_LIMIT"
    return note


def build_info(bindir):
    """Returns (build type, warnings) for the solvers in bindir."""
    cache, warn = bindir.parent / "CMakeCache.txt", []
    m = re.search(r"^CMAKE_BUILD_TYPE:\w+=(.*)$", cache.read_text(), re.M) if cache.is_file() else None
    build = (m.group(1) if m else "") or "unknown"
    if build != "Release":
        warn.append(f"{bindir} is a {build} build, not Release: do not use its timings")
    built = min((bindir / x).stat().st_mtime for x in ("mbnb", "mbnbparmpi"))
    newer = [f.name for f in (ROOT / "src").rglob("*")
             if f.suffix in (".cpp", ".h") and f.stat().st_mtime > built]
    if newer:
        warn.append(f"{bindir} is older than {', '.join(sorted(newer)[:3])}"
                    f"{' ...' if len(newer) > 3 else ''}: run make install there")
    return build, warn


def load_library(solu, data):
    """Returns {name: dict(convex, sense, primal, dual)}, values in the library's sense."""
    csv.field_size_limit(10**9)
    vals = {}
    for line in Path(solu).read_text().splitlines():
        f = line.split()
        if len(f) >= 2:
            vals.setdefault(f[1], {})[f[0].strip("=")] = float(f[2]) if len(f) > 2 else None
    lib = {}
    with open(data, newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            v = vals.get(row["name"], {})
            sense = -1.0 if row["objsense"] == "max" else 1.0
            worst = sense * math.inf
            lib[row["name"]] = dict(
                convex={"True": "yes", "False": "no"}.get(row["convex"], "unknown"),
                sense=sense,
                # no solution known, or proven infeasible: the worst possible value
                primal=v.get("opt", v.get("best", worst)),
                dual=worst if "inf" in v else v.get("opt", v.get("bestdual", -worst)))
    return lib


def slack(tol, *v):
    return max([1e-4] + [tol * abs(x) for x in v if math.isfinite(x)])


def contradiction(r, ref, tol):
    """Why the result r of one solver cannot be right, or ''."""
    # Work in minimisation form: dual <= optimum <= primal.
    primal, dual = ref["sense"] * ref["primal"], ref["sense"] * ref["dual"]
    st, obj, bound = r["status"], ref["sense"] * float(r["obj"]), ref["sense"] * float(r["bound"])
    if st == "INFEASIBLE":
        return "infeasible, but the library has a solution" if primal < math.inf else ""
    if st == "UNBOUNDED":
        return "unbounded, but the library has a bound" if dual > -math.inf else ""
    if st == "OPTIMAL" and not math.isfinite(obj):
        return "optimal without an objective value"
    if math.isfinite(obj) and obj < dual - slack(tol, obj, dual):
        return ("has a solution, but the library says infeasible" if dual == math.inf else
                f"objective is better than the library bound by {dual - obj:.6g}")
    if st == "OPTIMAL" and obj > primal + slack(tol, obj, primal):
        return f"objective is worse than the library by {obj - primal:.6g}"
    if st == "TIME_LIMIT" and bound > primal + slack(tol, bound, primal):
        return "bound excludes the library solution"
    return ""


def disagreement(m, s, tol):
    """How the MPI result m and the mbnb result s contradict each other, or ''."""
    def val(r, k):
        return s["sense"] * float(r[k])

    done = {"OPTIMAL", "INFEASIBLE", "UNBOUNDED"}
    if m["status"] in done and s["status"] in done:
        if m["status"] != s["status"]:
            return "mpi and mbnb: status differs"
        if m["status"] == "OPTIMAL":
            a, b = val(m, "obj"), val(s, "obj")
            if not abs(a - b) <= slack(tol, a, b):
                return f"mpi and mbnb: objectives differ by {abs(a - b):.6g}"
        return ""

    # At least one run hit the time limit. Any solution found by one solver must
    # not lie below the lower bound proven by the other.
    for x, y, nx, ny in ((m, s, "mpi", "mbnb"), (s, m, "mbnb", "mpi")):
        ub = val(x, "obj")
        if not ub < math.inf:
            continue                                   # x has no solution
        if y["status"] == "INFEASIBLE":
            return f"{nx} has a solution but {ny} says infeasible"
        lb = val(y, "bound")
        if math.isfinite(lb) and ub < lb - slack(tol, ub, lb):
            return f"{nx} solution is better than the {ny} bound"
    return ""


def judge(m, s, ref, tol):
    """Returns (verdict, wrong, reason). ref is the library entry, or None."""
    runs = [(n, r) for n, r in (("mpi", m), ("mbnb", s)) if r["status"] != "ERROR"]
    why = {n: contradiction(r, ref, tol) for n, r in runs} if ref else {}
    bad = [n for n in why if why[n]]
    # No node processed: the answer came from presolve.
    presolve = [n for n, r in runs if n in bad and r["status"] != "TIME_LIMIT" and
                str(r["nodes"]) == "0"]
    for n in presolve:
        why[n] = "wrong answer from presolve, " + why[n]
    wrong = "both" if len(bad) == 2 else "".join(bad)
    reasons = [f"{n}: {why[n]}" for n in bad]
    if len(runs) == 2 and not bad:
        reasons = [x for x in [disagreement(m, s, tol)] if x]
    reason = "; ".join(reasons)
    if len(runs) < 2:
        return "ERROR", wrong, reason
    if reason:
        convex = ref["convex"] if ref else "yes"       # own files: any difference counts
        if convex != "yes" and not presolve:
            return "NONCONVEX" if convex == "no" else "UNKNOWN", wrong, reason
        return {"mpi": "ERROR", "": "MISMATCH"}.get(wrong, "SOLVER_ERROR"), wrong, reason
    if "TIME_LIMIT" in (m["status"], s["status"]):
        return "INCONCLUSIVE", "", ""
    return "MATCH", "", ""


def solve_one(nl, a):
    name = nl.stem
    hard_limit = a.time_limit + a.grace + KILL_MARGIN
    log_m, log_s = a.out / f"{name}.mpi.log", a.out / f"{name}.mbnb.log"
    m, note_m = read_mpi(*run(mpi_cmd(nl, a), log_m, hard_limit), log_m, a)
    s, note_s = read_mbnb(*run(mbnb_cmd(nl, a), log_s, hard_limit), log_s, a)
    ref = a.library.get(name) if nl.parent == a.nl_dir.resolve() else None
    if ref and s["status"] != "ERROR" and s["sense"] != ref["sense"]:
        # The .nl file states the problem with the other sign: no usable library value.
        worst = s["sense"] * math.inf
        ref = dict(ref, sense=s["sense"], primal=worst, dual=-worst)
        note_s = "; ".join(x for x in (note_s, "objective sense differs from the library") if x)
    # Before enforce_limit: late answers count. What a hung run printed is checked too.
    # After an engine error the objective and bound are still valid, so check those as well.
    engine_error = m["status"] == "ERROR" and m.get("engine_error", False)
    m2, s2 = (dict(r, status="TIME_LIMIT") if r["status"] == "HANG" or
              (r is m and engine_error) else r for r in (m, s))
    verdict, wrong, reason = judge(m2, s2, ref, a.tol)
    if "HANG" in (m["status"], s["status"]) and verdict not in ("ERROR", "MISMATCH", "SOLVER_ERROR"):
        verdict = "HANG"
    elif engine_error and verdict == "INCONCLUSIVE":
        verdict = "ENGINE_ERROR"
        note_m += "; engine errors that mbnb would ignore"
    late = [x for x in (enforce_limit("mpi", m, a.time_limit),
                        enforce_limit("mbnb", s, a.time_limit)) if x]
    if late and verdict == "MATCH":
        verdict = "INCONCLUSIVE"
    row = dict(instance=name, engine=a.nlp_engine, build=a.build, verdict=verdict, wrong=wrong,
               convex=ref["convex"] if ref else "not in library",
               lib_obj=ref["primal"] if ref else "", lib_bound=ref["dual"] if ref else "",
               note="; ".join(n for n in (reason, note_m, note_s, *late) if n))
    row.update({k: m[k] for k in RESULT_KEYS})
    row.update({k: m.get(k, "") for k in FALLBACK_KEYS})
    row.update({f"mbnb_{k}": s[k] for k in ("status", "obj", "bound", "nodes", "wall")})
    both = m["status"] == s["status"] == "OPTIMAL"
    row["speedup"] = (f"{float(s['wall']) / float(m['wall']):.2f}"
                      if both and float(m["wall"]) > 0 else "")
    return row


def find_instances(a):
    names = list(a.instances)
    if a.list:
        for line in Path(a.list).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                names.append(line)
    paths, missing = [], []
    for n in names:
        cand = [Path(n), a.nl_dir / n, a.nl_dir / f"{n}.nl"]
        hit = next((c for c in cand if c.is_file()), None)
        if hit is None:
            missing.append(n)
        elif hit.resolve() not in paths:
            paths.append(hit.resolve())
    if missing:
        sys.exit("instances not found: " + ", ".join(missing))
    stems = [p.stem for p in paths]
    clash = sorted({x for x in stems if stems.count(x) > 1})
    if clash:
        sys.exit("different files with the same name: " + ", ".join(clash))
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instances", nargs="*")
    p.add_argument("--list", help="file with one instance per line")
    p.add_argument("--np", type=int, required=True, help="MPI ranks: 1 master + workers")
    p.add_argument("--time-limit", type=float, required=True, help="seconds, for each solver")
    p.add_argument("--nlp-engine", choices=["ipopt", "filter-sqp"], default="ipopt",
                   help="NLP engine for both solvers (default ipopt)")
    p.add_argument("--opts", default="",
                   help='more options for both solvers, e.g. "--tree_search bfs"')
    p.add_argument("--mpirun-args", default="", help="extra mpirun arguments")
    p.add_argument("--jobs", type=int, default=1,
                   help="instances at a time (default 1; more makes the timings unreliable)")
    p.add_argument("--tol", type=float, default=1e-4,
                   help="relative objective tolerance (default 1e-4; at least 1e-4 absolute, "
                        "since mbnb prints 4 decimals)")
    p.add_argument("--grace", type=float, default=120,
                   help="a run is hung this many seconds after the time limit; must be longer "
                        "than the slowest node (default 120)")
    p.add_argument("--bin", type=Path, default=ROOT / "buildRelease/bin",
                   help="directory with the solvers (default buildRelease/bin)")
    p.add_argument("--nl-dir", type=Path, default=ROOT / "MINLPLib/minlplib_nl/minlplib/nl")
    p.add_argument("--solu", type=Path, default=ROOT / "MINLPLib/minlplib_sol.txt",
                   help="MINLPLib solution file")
    p.add_argument("--instance-data", type=Path, default=ROOT / "MINLPLib/instancedata.csv",
                   help="MINLPLib instance data, for the convexity flag")
    p.add_argument("--out", type=Path, help="output directory (default buildDev/bench_<date>)")
    a = p.parse_args()

    if "nlp_engine" in a.opts or "qp_engine" in a.opts:
        p.error("choose the engine with --nlp-engine, not --opts")

    paths = find_instances(a)
    if not paths:
        p.error("no instances given")
    if a.np < 2 or a.jobs < 1 or a.time_limit <= 0:
        p.error("need --np >= 2, --jobs >= 1 and --time-limit > 0")
    if a.np * a.jobs > (os.cpu_count() or 1):
        p.error(f"np x jobs = {a.np * a.jobs} is more than the {os.cpu_count()} hardware threads")
    for exe in ("mbnb", "mbnbparmpi"):
        if not (a.bin / exe).is_file():
            p.error(f"{a.bin / exe} not found")
    for f, url in ((a.solu, "minlplib.solu"), (a.instance_data, "instancedata.csv")):
        if not f.is_file():
            p.error(f"{f} not found; get it from https://www.minlplib.org/{url}")
    a.build, warnings = build_info(a.bin.resolve())
    for w in warnings:
        print("WARNING:", w, file=sys.stderr)
    a.library = load_library(a.solu, a.instance_data)
    a.out = a.out or ROOT / "buildDev" / time.strftime("bench_%Y%m%d_%H%M%S")
    a.out.mkdir(parents=True, exist_ok=True)

    counts, flagged, strict, failed, solved = {}, [], [], False, [0, 0]
    csv_path = a.out / "results.csv"
    fmt = "{:<24} {:<11} {:>15} {:>9}   {:<11} {:>15} {:>9}   {}"
    print(fmt.format("instance", "mpi", "obj", "wall", "mbnb", "obj", "wall", "verdict"))
    with open(csv_path, "w", newline="") as f, ThreadPoolExecutor(a.jobs) as pool:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in pool.map(lambda nl: solve_one(nl, a), paths):
            w.writerow(r)
            f.flush()                                  # keep finished rows if interrupted
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
            solved[0] += r["status"] in SOLVED
            solved[1] += r["mbnb_status"] in SOLVED
            failed |= r["verdict"] in ("MISMATCH", "ERROR") or r["status"] == "HANG"
            if r["verdict"] in ("HANG", "MISMATCH", "ERROR", "SOLVER_ERROR"):
                flagged.append(f"  {r['instance']}: {r['verdict']}, {r['note']}")
            if r["verdict"] == "ENGINE_ERROR":
                strict.append(f"  {r['instance']}: mbnb {r['mbnb_status']}, {r['note']}")
            print(fmt.format(r["instance"], r["status"], r["obj"], r["wall"],
                             r["mbnb_status"], r["mbnb_obj"], r["mbnb_wall"],
                             r["verdict"] + (f" ({r['note']})" if r["note"] else "")), flush=True)
    if flagged:
        print("\nFlagged:\n" + "\n".join(flagged))
    if strict:
        print("\nStricter checking, not a bug (engine errors that mbnb ignores):\n" + "\n".join(strict))
    print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    print(f"solved within {a.time_limit:g} s: mbnbparmpi {solved[0]}, mbnb {solved[1]}, "
          f"of {len(paths)} ({a.build} build)")
    print(f"CSV and logs: {a.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
