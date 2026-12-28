#!/usr/bin/env python3
"""Extra analysis: factors of the throughput ratio, and time per iteration with one worker. Run from the repo root."""
import io,contextlib,math,re,sys
src=open('bench/measure_20261227/report.py').read().split('if all((i, "w7")')[0].replace('__file__','"bench/measure_20261227/report.py"')
exec(src)
print("factors: ideal7 * nodeTimeShare ratio * solves/node * iters/solve * us/iter = thr")
for i in B:
    s,w=timing(LOGS/f"{i}.w7.log"); m=mbnb_stats(LOGS/f"{i}.mbnb.log"); r=rows[i,"w7"]; W=float(r["wall"]); mw=float(rows[i,"mbnb"]["wall"]); N=float(r["nodes"])
    a,b=s["nlp"]-s["nlpSB"],m["t"]-m["tsb"]; na,nb=s["solves"]-s["solvesSB"],m["solves"]-m["sb"]; ia,ib=s["iters"]-s["itersSB"],m["it"]-m["itsb"]
    allsh=s["nlp"]/(7*W)
    f=dict(nonNLP=allsh/(m["t"]/mw), SB=(a/s["nlp"])/(b/m["t"]), spn=(nb/m["nodes"])/(na/N), it=(ib/nb)/(ia/na), us=(b/ib)/(a/ia))
    t=(N/W)/(m["nodes"]/mw)
    print(i,{k:round(v,3) for k,v in f.items()},"prod",round(7*math.prod(f.values()),3),"thr",round(t,3),"mbnb SB share",round(m["tsb"]/mw,4),"mbnb nlp share",round(m["t"]/mw,4), "log share", {k:round(math.log(v)/math.log(t/7),2) for k,v in f.items()}, "nodes ratio",round(N/m["nodes"],2),"speedup",round(mw/W,2),"failed",s["failed"])
    print("   pilot:",[(r["solver"],r["nodes"],r["wall"],r["status"]) for r in pilot if r["instance"]==i])
print("w1 us/iter vs mbnb")
for i in C:
    m=mbnb_stats(LOGS/f"{i}.mbnb.log")
    for v in("w1_onetask","w1_split"):
        s,_=timing(LOGS/f"{i}.{v}.log"); print(i,v,"us/it",round(1e6*s["nlp"]/s["iters"]),"mbnb",round(1e6*m["t"]/m["it"]),"setup s",round(s["setup"],2),"solves",int(s["solves"]),int(m["solves"]),"iters",int(s["iters"]),int(m["it"]),"SB",int(s["solvesSB"]),"SBtime",round(s["nlpSB"],1),"mbnbSBt",round(m["tsb"],1))
