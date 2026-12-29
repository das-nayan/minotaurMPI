#!/usr/bin/env bash
# The Ipopt fallback (MPIIpoptEngine). fallback.cpp makes chosen Ipopt solves fail.
#  - first solve fails, fallback works: OPTIMAL with the right objective, no failed task,
#    every failure rescued, in nodes and in strong branching
#  - fallback fails too, or is off: never a wrong answer. ERROR, or OPTIMAL with the right
#    objective if the task's retry works or its bound doesn't matter
# Usage: scripts/mpi_tests/fallback.sh [build dir]      (about 1 min; needs MINLPLib/)
cd "$(dirname "$0")/../.." || exit 1
B=$PWD/${1:-buildRelease}; NL=MINLPLib/minlplib_nl/minlplib/nl; SO=$B/fallback.so
mpicxx -std=c++17 -shared -fPIC -w $(pkg-config --cflags third-party/lib/pkgconfig/ipopt.pc) \
  -Ithird-party/include -o "$SO" scripts/mpi_tests/fallback.cpp -ldl || exit 1
unset ${!MPI_*}
one() { # instance:objective np kind settings...
  local c=$1 np=$2 kind=$3 out rc r f ok=FAIL; shift 3
  out=$(env "$@" timeout -k 5 100 mpirun --bind-to none -np $np -x LD_PRELOAD="$SO" "$B/bin/mbnbparmpi" \
        --nlp_engine ipopt --time_limit 60 $NL/${c%:*}.nl 2>&1); rc=$?
  r=$(grep '^RESULT' <<<"$out"); f() { grep -oP " $1=\K\S+" <<<"$r"; }
  local right=0; awk -v a="$(f obj)" -v b="${c#*:}" 'BEGIN{d=a-b; exit !(d*d <= (1e-4*b)^2)}' && right=1
  local gaveup=$(grep -c 'given up' <<<"$out") failed=$(grep -c 'TASK FAILED' <<<"$out")
  if [ $rc = 0 ] && [ "$(f nlp_fail)" -gt 0 ]; then
    case $kind in
      rescued) [ "$(f status) $right $failed" = "OPTIMAL 1 0" ] && [ $(f fb_ok) = $(f nlp_fail) ] && ok=PASS;;
      both)    [ "$(f fb_ok) $(f fb_tried)" = "0 $(f nlp_fail)" ];;
      off)     [ "$(f fb_tried)" = 0 ];;
    esac && case $kind in both|off)
      [ "$(f status) $right" = "OPTIMAL 1" ] || { [ "$(f status)" = ERROR ] && [ $gaveup -gt 0 ]; } && ok=PASS;; esac
  fi
  echo "$ok ${c%:*} np=$np $kind $* rc=$rc status=$(f status) obj=$(f obj) nodes=$(f nodes) fail=$(f nlp_fail) ok=$(f fb_ok) sb=$(f nlp_fail_sb)/$(f fb_ok_sb) failed_tasks=$failed"
}
inst() { # instance:objective
  local c=$1 np s; for np in 2 5; do
    for s in -3 4; do                                    # error, diverging iterates
      one $c $np rescued FB_STATUS=$s FB_EVERY=1                       # every solve
      one $c $np rescued FB_STATUS=$s FB_FROM=2 FB_EVERY=7
      one $c $np rescued FB_STATUS=$s FB_FROM=2 FB_EVERY=7 MPI_USE_DRIVER=0
    done
    one $c $np both FB_STATUS=-3 FB_BOTH=-3 FB_FROM=5 FB_EVERY=9
    one $c $np both FB_STATUS=-3 FB_BOTH=-2 FB_FROM=5 FB_EVERY=9       # -2: must not count as infeasible
    one $c $np off  FB_STATUS=-3 MPI_NLP_FALLBACK=0 FB_FROM=5 FB_EVERY=9
  done
}
# five instances side by side: at most 25 ranks for a moment, about 15 on average
for c in ex1223:4.57958 tls2:5.3 clay0203m:41573.26 flay03m:48.98979 st_test3:-7; do inst $c & done | tee /dev/stderr | awk '/^PASS/{p++} {n++} END{print "passed " p+0 "/" n; exit p!=n}'
