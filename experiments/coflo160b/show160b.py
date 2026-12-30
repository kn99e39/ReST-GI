import json, sys
t=open(sys.argv[1],encoding="utf8").read(); r=json.loads(t[t.index("\n{")+1:]); ks=list(r); print("%-34s"%"% off","object: "+" ".join("%9s"%k[:9] for k in ks),"| all | seen | renewed %")
for n in r[ks[0]]:
    f=lambda q:" ".join("%5s"%("-" if r[k][n].get(q) is None else "%.1f"%(100*r[k][n][q])) for k in ks); print("%-34s"%n,f("object"),"|",f("all"),"|",f("seen"),"|",f("renewed"))
