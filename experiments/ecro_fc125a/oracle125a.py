"""Independent matrix compression and physical-response capacity diagnostics."""
import argparse
from pathlib import Path

import numpy as np
import torch

from block125a import CAP,DEV,Parameters,configure,dictionary,entries,json_write,native_matrix,npz_write,to_native
from data125a import C,T,anchors,load_base,load_glossy,pt86,read
from fit125a import fit,matrix_metrics,nonnegative_factor,rel_l1
from train125a import native

@torch.no_grad()
def stratify(mat,n,seed):
    rng=np.random.default_rng(seed)
    x=mat.cpu().numpy()
    return torch.as_tensor(np.concatenate([rng.choice(i,min(n,len(i)),replace=False)
                          for k in np.unique(x) for i in [np.flatnonzero(x==k)]]),device=DEV)


def apply(m,s):
    return torch.einsum("noic,lnic->lnoc",m,s)


def independent(s,seed):
    n=len(s[0])
    rnd=torch.Generator(device=DEV).manual_seed(seed)
    x=torch.zeros_like(s[0])
    ix=torch.randint(64,(n,1,1),device=DEV,generator=rnd)
    x.scatter_(1,ix.expand(n,1,3),1)
    y=x+.5*x.roll(1,1)+.25*x.roll(16,1)
    z=torch.rand(s[0].shape,device=DEV,generator=rnd)
    return torch.cat((s,torch.stack((x,y,z))),dim=0)


@torch.no_grad()
def native_cases(root,bank):
    cases={}
    images={}
    for work in ("sss","er"):
        tags=("N5","N7") if work=="sss" else ("E2_T0","E2_T1")
        for seed in (1,2):
            model=load_base(seed) if work=="sss" else load_glossy(seed)
            for idx,tag in enumerate(tags):
                if work=="sss":
                    g,w=C.fixture(tag)
                    ctx=T.Ctx115(g,"C")
                    lamp=w
                    rng=C._fresh_scene(125100+idx)
                    _,new=next(rng)
                    while not C.light_valid(new[0]["pos"],g):
                        _,new=next(rng)
                    sx=[ctx.source(T.PT.Lights(l)) for l in (lamp,new)]
                else:
                    g,l=pt86.config(tag)
                    ctx=pt86.Ctx(g)
                    rng=np.random.default_rng(125145+idx)
                    sx=[ctx.source(pt86.Lights(a)) for a in (pt86.S.FX["light_sets"][l],pt86.S.sample_light(rng,g))]
                gs,_,f=anchors(model,ctx)
                ix=stratify(gs.mat,12,125199+idx)
                a,c=f["a"][ix],f["c"][ix]
                m=native_matrix(a,c)
                s=independent(torch.as_tensor(np.stack(sx),device=DEV)[:,ix],125160)
                base=apply(m,s)
                dense_delta=max(rel_l1(v,native(a,c,w)) for v,w in zip(base,s))
                assert dense_delta<5e-6
                recon={}
                masks={}
                for mode in CAP:
                    p=fit(m,mode,bank)
                    recon[mode]=to_native(entries(p,bank))
                    masks[mode]=p.selector
                recon.update({f"rank{k}":nonnegative_factor(m,k) for k in (8,14)})
                case=dict(patches=len(ix),dense_vs_rank16=dense_delta,materials=gs.mat[ix].cpu().tolist(),
                          matrix={},peaks={})
                for k,x in recon.items():
                    case["matrix"][k]=matrix_metrics(x,m,s)
                    case["peaks"][k]={str(i):matrix_metrics(x[gs.mat[ix]==i],m[gs.mat[ix]==i],s[:,gs.mat[ix]==i])
                                       for i in gs.mat[ix].unique().tolist()}
                cases[f"{work}_{tag}_s{seed}"]=case
                if seed==1 and idx==0:
                    sel=int((m.amax((1,2,3))/m.mean((1,2,3)).clamp_min(1e-10)).argmax())
                    for k,x in dict(native=m,**recon).items():
                        images[f"{work}_{k}"]=x[sel].cpu().numpy()
                    images[f"{work}_B7_masks"]=masks["B7"][sel].cpu().numpy()
    npz_write(root/"plots"/"matrices.npz",**images)
    json_write(root/"native_capacity.json",cases)
    print("Native capacity",len(cases),flush=True)


@torch.no_grad()
def er_fit(root,bank):
    p=read(root/"physical"/"glossy_er.npz")
    m,a,b=(torch.as_tensor(p[k],device=DEV) for k in ("fit","held0","held1"))
    y=(a+b)*.5
    rng=np.random.default_rng(125513)
    geom=pt86.S.sample_geom(rng)
    ctx=pt86.Ctx(geom)
    gs,_,f=anchors(load_glossy(1),ctx)
    ix=stratify(gs.mat,12,125877)
    state=gs.mat[ix]
    src=torch.as_tensor(np.stack([ctx.source(pt86.Lights(pt86.S.sample_light(rng,geom))) for _ in range(2)]),device=DEV)[:,ix]
    src=independent(src,125149)
    pred={k:to_native(entries(fit(m,k,bank),bank)) for k in CAP}
    pred.update({f"rank{k}":nonnegative_factor(m,k) for k in (8,14,16)})
    out={}
    for mat in range(len(a)):
        sel=state==mat
        if not sel.any():
            continue
        sz=int(sel.sum())
        again=lambda x:x[mat:mat+1].expand(sz,-1,-1,-1)
        out[str(mat)]={k:matrix_metrics(again(x),again(y),src[:,sel])
                       for k,x in {"independent_split":a,"fit_stream":m,**pred}.items()}
        out[str(mat)]["historical"]=matrix_metrics(native_matrix(f["a"][ix[sel]],f["c"][ix[sel]]),
                                                again(y),src[:,sel])
    matrices={**pred,"ref":y,"half0":a,"half1":b}
    npz_write(root/"plots"/"er_matrices.npz",**{k:v.cpu().numpy() for k,v in matrices.items()})
    json_write(root/"er_capacity.json",out)
    print("ER capacity",list(out),flush=True)


def sss_action_fit(root,bank,tag):
    m=load_base(1)
    geom,_=C.fixture(tag)
    ctx=T.Ctx115(geom,"C")
    gs,_,f=anchors(m,ctx)
    ix=stratify(gs.mat,16,125802)
    p=read(root/"physical"/f"sss_{tag}.npz")
    src=torch.as_tensor(p["source"],device=DEV)[:,ix]
    a,b=torch.as_tensor(p["ref"],device=DEV)[:,:,ix].unbind(1)
    y=(a+b)*.5
    out=Path(root/"physical"/f"sss_{tag}_fit.json")
    w=torch.as_tensor(p["count"],device=DEV)[ix]>0
    ca=[f[k][ix] for k in ("a","c")]
    native_m=native_matrix(*ca)
    records={}
    combined={"historical":apply(native_m,src)}
    for mode in (*CAP,"rank16"):
        if mode=="rank16":
            vals=[torch.zeros_like(v,requires_grad=True) for v in ca]
            matrix=lambda:native_matrix(*(x*torch.exp(v.clamp(-7,7)) for x,v in zip(ca,vals)))
        else:
            pars=fit(native_m,mode,bank)
            start=pars.coeff.clamp_min(pars.coeff.mean()*.018)
            vals=[torch.zeros_like(start,requires_grad=True)]
            matrix=lambda:to_native(entries(Parameters(start*vals[0].clamp(-7,7).exp(),pars.selector,mode),bank))
        opt=torch.optim.Adam(vals,lr=.035)
        mask=w[None,...,None]
        base=(y[:12]*mask).abs().mean((0,2,3))+.01*y[:12].mean().clamp_min(1e-8)
        for step in range(320):
            pred=apply(matrix(),src[:12])
            error=((pred-y[:12])*mask).square().mean((0,2,3))/base.square()
            loss=error.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            combined[mode]=apply(matrix(),src)
    combined["independent_split"]=a
    for key,x in combined.items():
        z=b if key=="independent_split" else y
        records[key]={}
        for name,sel in (("all",w),("sss",w&(gs.mat[ix,None]==2)),("opaque",w&(gs.mat[ix,None]!=2))):
            records[key][name]=dict(fit=rel_l1(x[:12,sel],z[:12,sel]),held=rel_l1(x[12:,sel],z[12:,sel]),
                  held_by_light=[rel_l1(v[sel],t[sel]) for v,t in zip(x[12:],z[12:])],
                  held_energy=rel_l1((x[12:]*sel[...,None]).sum(2),(z[12:]*sel[...,None]).sum(2)),
                  observed_cells=int(sel.sum()))
    # Preserve a physically useful held example for the reviewer.
    sel=int((y[12:,:, :,0].sum((0,2))*(gs.mat[ix]==2)).argmax())
    npz_write(root/"plots"/f"sss_{tag}.npz",reference=y[12:,sel].cpu().numpy(),
              **{k:x[12:,sel].cpu().numpy() for k,x in combined.items()})
    json_write(out,dict(geometric_patches=len(ix),method="320 direct positive action steps, selectors fixed at native-fit template",
                        scores=records))
    print("SSS oracle",tag,len(ix),flush=True)


def run(root):
    configure()
    _,bank=dictionary(DEV)
    native_cases(root,bank)
    er_fit(root,bank)
    for tag in ("N5","N7"):
        sss_action_fit(root,bank,tag)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
