#!/usr/bin/env bash
# E3: if a node fails in the master's ramp-up, ramp-up stops, the open nodes (the failed
# one included) go to the workers, and the run still ends OPTIMAL with the right objective.
# Usage: scripts/mpi_tests/rampfail.sh [build dir]      (about 30 s; needs MINLPLib/)
cd "$(dirname "$0")/../.." || exit 1
B=$PWD/${1:-buildRelease}; NL=MINLPLib/minlplib_nl/minlplib/nl; SO=$B/rampfail.so
mpicxx -std=c++17 -shared -fPIC -w -fno-access-control -I"$B/include/minotaur" -Isrc/base -Isrc/interfaces \
  $(pkg-config --cflags third-party/lib/pkgconfig/ipopt.pc) -o "$SO" scripts/mpi_tests/rampfail.cpp -ldl || exit 1
pass=0; all=0; hit=0
for c in ex1223:4.57958 tls2:5.3 clay0203m:41573.26 flay03m:48.98979; do
  for np in 2 5 9; do for f in engine:2 engine:3 engine:6 nocand:1 nocand:4; do
    out=$(timeout -k 5 60 mpirun --bind-to none -np $np -x RAMPFAIL=$f -x LD_PRELOAD="$SO" \
          "$B/bin/mbnbparmpi" --nlp_engine ipopt $NL/${c%:*}.nl 2>&1); rc=$?
    st=$(grep -oP '^RESULT.* status=\K\S+' <<<"$out"); obj=$(grep -oP '^RESULT.* obj=\K\S+' <<<"$out")
    early=$(grep -c 'ramp-up stopped early' <<<"$out"); term=$(grep -c '\] terminating' <<<"$out"); ok=FAIL
    [ $rc = 0 ] && [ "$st" = OPTIMAL ] && [ $term = $((np-1)) ] &&
      awk -v a="$obj" -v b="${c#*:}" 'BEGIN{d=a-b; exit !(d*d <= (1e-4*b)^2)}' && ok=PASS
    [ $ok = PASS ] && pass=$((pass+1)); all=$((all+1)); hit=$((hit+early))
    echo "$ok ${c%:*} np=$np $f rc=$rc status=$st obj=$obj stopped_early=$early tasks=$(grep -oP '^RESULT.* tasks=\K\d+' <<<"$out")"
  done; done
done
echo "passed $pass/$all, ramp-up stopped early in $hit"; [ $pass = $all ] && [ $hit -gt 0 ]
