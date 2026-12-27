#!/usr/bin/env bash
# "Infeasible point with nothing to branch on" (fo7_ar3_1): the solver used to crash.
# nocand.cpp forces the situation. If it happens in one task, the run must still end
# OPTIMAL with the right objective; if it happens in every task, ERROR. Never a crash.
# Usage: scripts/mpi_tests/nocand.sh [build dir]      (about 40 s; needs MINLPLib/)
cd "$(dirname "$0")/../.." || exit 1
B=$PWD/${1:-buildRelease}; NL=MINLPLib/minlplib_nl/minlplib/nl; SO=$B/nocand.so
mpicxx -std=c++17 -shared -fPIC -w -I"$B/include/minotaur" -o "$SO" scripts/mpi_tests/nocand.cpp -ldl || exit 1
pass=0; all=0
for c in ex1223:4.57958 tls2:5.3 clay0203m:41573.2 flay03m:48.98979; do
  for np in 2 5; do for driver in 1 0; do for bad in 1 999999; do
    out=$(timeout -k 5 60 mpirun --bind-to none -np $np -x MPI_USE_DRIVER=$driver -x MPI_TASKS_PER_WORKER=1 \
          -x NOCAND_TASKS=$bad -x LD_PRELOAD="$SO" "$B/bin/mbnbparmpi" --nlp_engine ipopt $NL/${c%:*}.nl 2>&1); rc=$?
    st=$(grep -o ' status=[A-Z_]*' <<<"$out" | tail -1); obj=$(grep -oP '^RESULT.* obj=\K\S+' <<<"$out")
    seen=$(grep -c 'nothing to branch on' <<<"$out"); want=$([ $bad = 1 ] && echo OPTIMAL || echo ERROR); ok=FAIL
    if [ $rc = 0 ] && [ "$seen" -gt 0 ] && [ "$st" = " status=$want" ]; then
      [ $want = ERROR ] || awk -v a="$obj" -v b="${c#*:}" 'BEGIN{d=a-b; exit !(d*d <= (1e-4*b)^2)}' && ok=PASS
    fi
    [ $ok = PASS ] && pass=$((pass+1)); all=$((all+1))
    echo "$ok ${c%:*} np=$np driver=$driver bad_tasks=$bad rc=$rc$st obj=$obj failures=$seen"
  done; done; done
done
echo "passed $pass/$all"; [ $pass = $all ]
