"""Flux and block error of the physical states of two partitions against the reference and the path orders (worklog 4.7)."""
import json
import numpy as np
import sys
S = sys.argv[1] + "/"      # folder with the grid run (physical_h0, R0_h*, paths_s*), e2/ and l/
g=np.load(S+"physical_h0.npz"); e=np.load(S+"e2/physical_h0.npz"); l=np.load(S+"l/physical_h0.npz")
R=[np.load(S+f"R0_h{i}.npz")["R"].reshape(256,256,3) for i in (0,1)]; P=[np.load(S+f"paths_s{i}.npz") for i in (1,2)]
print({k:P[1][k].shape for k in P[1]}); parts=json.load(open(S+"physical_h0.json"))["parts"]; part=g["part"]; on=part<len(parts)
print("parts",parts, "same pixel parts", (e["part"]==part).mean())
tot=lambda d:d["EMIT"]+d["L1"]+d["L2"]+d["b2"]+d["b3p"]
bl=lambda x,n=8:(np.where(on[...,None],x,0)).reshape(256//n,n,256//n,n,3).mean((1,3))
rel=lambda a,b: float(np.linalg.norm(bl(a)-bl(b))/np.linalg.norm(bl(b)))
rm=(R[0]+R[1])/2
print("reference halves apart", round(rel(R[0],R[1]),4))
for n,d in (("grid .2",g),("atlas .2 sep",e)):
    print(n,"total: block rel L2",round(rel(tot(d),rm),4),"flux",np.round(tot(d)[on].sum(0)/rm[on].sum(0),4))
    for k,p in enumerate(parts):
        m=part==k
        if m.sum()>300: print("    ",p,int(m.sum()),np.round(tot(d)[m].sum(0)/rm[m].sum(0),3))
ks=[k for k in P[1] if P[1][k].size==65536*3]; print(ks)
for k in ks:
    a=(P[0][k] if k in P[0] else P[1][k]).reshape(256,256,3); b=P[1][k].reshape(256,256,3); m=(a+b)/2
    print(k,"paths flux",np.round(m[on].sum(0),2), "halves apart",round(rel(a,b),3), {n:{o:(np.round(d[o][on].sum(0)/m[on].sum(0),3).tolist(),round(rel(d[o],m),3)) for o in ("b2","b3","b3p")} for n,d in (("grid",g),("atlas",e))})
print("---- orders vs paths")
o=[p["orders"].reshape(17,256,256,3) for p in P]; m=(o[0]+o[1])/2
want=dict(L2=m[2],b2=m[3],b3=m[4] if False else None,b3p=m[4:].sum(0)); halves=dict(L2=(o[0][2],o[1][2]),b2=(o[0][3],o[1][3]),b3p=(o[0][4:].sum(0),o[1][4:].sum(0)))
for k in ("L2","b2","b3p"):
    print(k,"paths halves apart",round(rel(*halves[k]),3),{n:(np.round(d[k][on].sum(0)/want[k][on].sum(0),3).tolist(),round(rel(d[k],want[k]),3)) for n,d in (("grid",g),("atlas",e))})
    for i,p in enumerate(parts):
        q=part==i
        if q.sum()>300 and k!="L2": print("    ",p,"grid",np.round(g[k][q].sum(0)/want[k][q].sum(0),2),"atlas",np.round(e[k][q].sum(0)/want[k][q].sum(0),2))
t=m[0:].sum(0)
for n,d in (("grid",g),("atlas",e)): print(n,"total vs path orders sum", round(rel(tot(d),t),4), np.round(tot(d)[on].sum(0)/t[on].sum(0),3))
print("near columns" ); 
