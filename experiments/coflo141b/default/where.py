import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A,B=sys.argv[1:3]; a,b=(np.load(f"default141b/quality_{k}.npz") for k in (A,B)); M=np.load("C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz"); s=lambda v:np.where((v:=np.clip(v,0,1))<=.0031308,12.92*v,1.055*np.maximum(v,.0031308)**(1/2.4)-.055)
N=512; Bk=8; n=N//Bk; fig,ax=plt.subplots(3,5,figsize=(24,15)); P=np.load("data/b141/dining_fit.npz"); mesh=P["mesh"]; names=[str(x) for x in P["names"]]
for i,k in enumerate((0,16,32)):
    y=s(M[f"frame_{i}"].astype(float)); f=f"by_default, 4, {k}"; u,v=(s(z[f].astype(float)) for z in (a,b)); eu,ev=((x-y)**2 for x in (u,v)); g=lambda e:e.sum(2).reshape(n,Bk,n,Bk).sum((1,3)); d=g(ev)-g(eu); o=np.sort(d.ravel())[::-1]; S=d.sum()
    db=[-10*np.log10(e.mean()) for e in (eu,ev)]; w=np.argsort(-d.ravel())[:8]; print(k,"dB",np.round(db,2),"worst 20 blocks %.0f %% of the net loss, worst 60 %.0f %%"%(100*o[:20].sum()/S,100*o[:60].sum()/S),"gain elsewhere %.0f %%"%(100*d[d<0].sum()/S),"worst (x,y):",[(int(j%n)*8,int(j//n)*8,round(float(d.ravel()[j]),2)) for j in w])
    without=np.ones(n*n,bool); without[np.argsort(-d.ravel())[:20]]=False; q=[-10*np.log10(g(e).ravel()[without].sum()/(without.sum()*64*3)) for e in (eu,ev)]; print("   without these 20 blocks:",np.round(q,2))
    j=w[0]; cy,cx=int(j//n)*8,int(j%n)*8; C=(slice(max(0,cy-40),min(N,cy+48)),slice(max(0,cx-50),min(N,cx+58)))
    for c,(t,x) in enumerate((("path traced",y),(A,u),(B,v))): ax[i,c].imshow(x[C],interpolation="nearest",extent=(C[1].start,C[1].stop,C[0].stop,C[0].start)); ax[i,c].set_title(f"{t}, frame {k}")
    for c,(t,x) in enumerate(((A,u),(B,v))): ax[i,3+c].imshow((x-y).mean(2)[C],cmap="RdBu_r",vmin=-.15,vmax=.15,interpolation="nearest",extent=(C[1].start,C[1].stop,C[0].stop,C[0].start)); ax[i,3+c].set_title(t+" less the reference")
plt.tight_layout(); plt.savefig(f"view/default_{A}_{B}.png",dpi=55)
