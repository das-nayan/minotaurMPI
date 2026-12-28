#!/usr/bin/env python3
"""Extra analysis of the logs: nodes and strong branching in ramp-up and donated tasks. Run from the repo root."""
import re,csv
from pathlib import Path
P=Path("bench/pilot_20261226/logs"); M=Path("bench/measure_20261227/logs")
pil=list(csv.DictReader(open("bench/pilot_20261226/results.csv")))
mb={r["instance"]:int(r["nodes"]) for r in pil if r["solver"]=="mbnb"}
def an(i,lab,f):
    t=f.read_text(errors="replace")
    ramp=re.search(r"\[Master\] (\d+) subproblems after (\d+) relaxations, incumbent=(\S+)",t)
    rows=re.findall(r"^(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s{2,}(.+)$",t,re.M)
    n={}; 
    for a,w,p,c,_ in rows: n[int(a)]=int(p)
    sb={}
    for a,k in re.findall(r"task (\d+) brancher:.*?strBrCalls=(\d+)",t): sb[int(a)]=sb.get(int(a),0)+int(k)
    ini=[v for a,v in n.items() if a<1000000]; don=[v for a,v in n.items() if a>=1000000]
    si=sum(v for a,v in sb.items() if a<1000000); sd=sum(v for a,v in sb.items() if a>=1000000)
    print(f"{i:15s}{lab:8s} mbnb={mb[i]} ramp tasks/relax={ramp.groups() if ramp else None} initial tasks={len(ini)} nodes={sum(ini)} ({sum(ini)/mb[i]:.2f}x) max={max(ini or [0])} | donated tasks={len(don)} nodes={sum(don)} ({sum(don)/mb[i]:.2f}x) one-node={sum(v<=1 for v in don)} | SB initial={si} donated={sd}")
for i in ["netmod_dol2","slay10m","batchs201210m","squfl025-025"]:
    if (M/f"{i}.w1_split14.log").is_file(): an(i,"w1x14",M/f"{i}.w1_split14.log")
    for r in (1,2,3): an(i,f"pilot{r}",P/f"{i}.mbnbparmpi.{r}.log")
for i in ["flay05m","procurement2mot","sssd16-07","unitcommit1"]: an(i,"w7",M/f"{i}.w7.log")
