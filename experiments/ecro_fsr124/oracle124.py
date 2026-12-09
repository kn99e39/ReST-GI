"""WL124 independent point oracle and fixed-budget fitting controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from basis124 import design, grid_index, positive_lsq
from backend124 import C, D115, fixture, NB

LUM=np.array([.2126,.7152,.0722])


def read(p):
    with np.load(p) as z:
        return {k:z[k] for k in z.files}


def archived(tag,q):
    """Original physical U according to the frozen WL115 construction."""
    import stageB115 as sb
    import eval114 as ev

    choices=[v for v in sb.eval_views().values() if v["key"]==tag]
    if not choices:
        return {}
    v=choices[0]
    t4,t16,w,pids=sb.tables(D115,v)
    if v["cls"]=="HELD_SEEN":
        coarse=ev.oracle_dense(C.WL114_ROOT,tag)["U_F"][:,0]
    else:
        with np.load(D115/"stageB"/"con"/f"car_{C.gdigest(v['g'])}.npz") as z:
            count=z["d_w"].sum(1)
            total=np.stack([z[f"d_HF{c}"].sum(1) for c in range(3)],-1)
            coarse=total/np.maximum(count[...,None],1)
    p,s,b=(q[k] for k in ("pid","cell","bin"))
    c=grid_index(q["xy"])
    loc=np.full(t4.shape[0],-1,dtype=np.int64)
    loc[pids]=np.arange(len(pids))
    from backend124 import CA
    z=t16[loc[p],CA.child_index_maps()[s,c],b]
    arms={"coarse_old":coarse[p,b],"dense4_old":t4[p,s,b],"car16_old":z}
    return {key:np.stack([val,val]) for key,val in arms.items()}

def rgb(v):
    return v.sum(-2)


def metrics(p,h,weights):
    # Cross products remove uncorrelated Monte Carlo noise between both
    # fit halves and both held physical target halves.
    rm=lambda r0,r1: float(np.sum(weights[:,None]*r0*r1,dtype=np.float64))
    den=max(rm(h[0],h[1]),1e-30)
    wsum=np.sum(weights[:,None]*h.mean(0),dtype=np.float64)
    num=rm(p[0]-h[0],p[1]-h[1])
    return {
        "cross_rel_rms":float(np.sqrt(max(num,0)/den)),
        "sample_relative_l1":float(np.sum(np.abs(p.mean(0)-h.mean(0))*weights[:,None])/max(wsum,1e-30)),
        "ref_noise":float(np.sqrt(max(rm((h[0]-h[1])/2,(h[0]-h[1])/2),0)/den)),
        "fit_noise":float(np.sqrt(max(rm((p[0]-p[1])/2,(p[0]-p[1])/2),0)/den)),
        "flux_ratio":float(np.sum(p.mean(0)*weights[:,None])/max(wsum,1e-30)),
        "signed_sq_ratio":float(num/den),
    }


def analyze(root,tag):
    out=root/f"oracle_{tag}.json"
    if out.exists():
        return json.loads(out.read_text())
    f=read(root/f"oracle_{tag}_fit.npz")
    h=read(root/f"oracle_{tag}_held.npz")
    idx=f["pid"].astype(np.int64)*16*NB+f["cell"].astype(np.int64)*NB+f["bin"]
    ids=idx[::len(idx)//len(np.unique(idx))]
    nobs=len(idx)//len(ids)
    assert np.array_equal(idx,np.repeat(ids,nobs))
    hidx=h["pid"].astype(np.int64)*16*NB+h["cell"].astype(np.int64)*NB+h["bin"]
    assert np.array_equal(hidx,idx) and not np.array_equal(f["xy"],h["xy"])
    target=rgb(h["ref"])
    weight=h["count"].mean(0)
    props=f["count"].max(0).reshape(-1,nobs)
    off=np.where(weight>0)[0]
    if not len(off):
        raise RuntimeError("No valid reference")
    # Every arm shares the same fitted rows and held coordinates. At bins
    # with no fit mass, the common coverage mask prevents unsupported claims.
    covers=np.repeat(props.sum(1)>0,nobs)
    mass=np.sum((target.mean(0)@LUM)*weight)
    coverage=float(np.sum((target.mean(0)@LUM)*weight*covers)/max(mass,1e-30))
    weight*=covers
    fit=rgb(f["ref"]).reshape(2,len(ids),nobs,3)
    xf=f["xy"].reshape(-1,2)
    xh=h["xy"].reshape(-1,2)
    preds=archived(tag,h)
    ma=np.eye(16)[grid_index(xf)].reshape(len(ids),nobs,16)
    mb=np.eye(16)[grid_index(xh)].reshape(len(ids),nobs,16)
    obs=f["count"].reshape(2,len(ids),nobs)
    pc=[]
    for i in range(2):
        nw=np.einsum("nqk,nq->nk",ma,obs[i])
        y=np.einsum("nqk,nqc->nkc",ma,fit[i]*obs[i,:,:,None])/nw[...,None].clip(1)
        pc.append((mb@y).reshape(-1,3))
    preds["pc16"]=np.stack(pc)
    kkt={}
    for k,arm in ((3,"fsr9"),(4,"fsr16")):
        a=design(xf,k).reshape(len(ids),nobs,k*k)
        b=design(xh,k).reshape(len(ids),nobs,k*k)
        logs=[]
        preds[arm]=np.zeros_like(preds["pc16"])
        for i in range(2):
            v,r=positive_lsq(a,fit[i],obs[i])
            logs.append({"max":float(r.max()), "p99":float(np.quantile(r,.99))})
            preds[arm][i]=(b@v).reshape(-1,3)
        kkt[arm]=logs
    scores={k:metrics(v,target,weight) for k,v in preds.items()}
    rad=target.mean(0)@LUM
    diag={}
    # Retain the top-energy tested (domain, angle) profile per fixture.
    # Use a fixed geometry-only half-domain edge band for the boundary check.
    energy=(rad*weight).reshape(len(ids),nobs).sum(1)
    j=int(np.argmax(energy))
    sel=slice(j*nobs,(j+1)*nobs)
    near_edge=np.min(np.minimum(xh,1-xh),axis=1)<.125
    rp=int(np.argmax(rad[sel]))
    useful=(weight[sel]>0)
    look={"position":xh[sel], "ref":rad[sel]}
    for arm,p in preds.items():
        z=p.mean(0)@LUM
        hit=int(np.argmax(np.where(useful,z[sel],-1)))
        look[arm]=z[sel]
        # Adjacent outward/inward sampled values test gradients in the same
        # cell, using common ordering and actual point separation.
        sort=np.lexsort((xh[sel,0],xh[sel,1]))
        a=xh[sel][sort]
        steps=np.maximum(np.linalg.norm(np.diff(a,axis=0),axis=1),1e-8)
        d0=np.diff(rad[sel][sort])/steps
        d1=np.diff(z[sel][sort])/steps
        diag[arm]={"peak_position_delta":float(np.linalg.norm(xh[sel][hit]-xh[sel][rp])),
                   "peak_amplitude_at_exact_peak_ratio":float(z[sel][rp]/max(rad[sel][rp],1e-30)),
                   "directional_row":int(ids[j]),
                   "spatial_gradient_rel_l1":float(np.abs(d1-d0).sum()/max(np.abs(d0).sum(),1e-30)),
                   "boundary":metrics(p[:,near_edge],target[:,near_edge],weight[near_edge])}
    aux={key:np.asarray(val) for key,val in look.items()}
    np.savez(root/f"oracle_profile_{tag}.npz",**aux)
    result={"fixture":tag,"number_domains":int(len(ids)//NB),"positions_per_domain_bin":nobs,
            "held_energy_supported":coverage,"summary":scores,"diagnostics":diag,"kkt":kkt,
            "provenance":{"fit":json.loads(str(f["meta"])),"held":json.loads(str(h["meta"]))}}
    out.write_text(json.dumps(result,indent=1),encoding="utf-8")
    print(tag, {k:v["cross_rel_rms"] for k,v in scores.items()},flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("tag")
    a=p.parse_args()
    analyze(a.root,a.tag)
