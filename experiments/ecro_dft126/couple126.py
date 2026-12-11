"""Qualify one functional free-space flight on unmodified WL86 relations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from physical126 import PRIMARY,LANES,as_columns,capture,make,response,rows
from data125a import read
from ports126 import BASES,Basis,DEV,KA,NB,configure,dense,evaluate,json_write,npz_write
from source125b import F,U,dr,mi
import model86


R=Basis("sh",degree=1,xy=2)
SPATIAL=Basis("spatial",xy=2)
FUNC="A4_local441"
BANK=128
RECEIVERS=16


def tensor(x,dtype=None):
    return torch.as_tensor(np.ascontiguousarray(x),dtype=dtype,device=DEV)


def relative(value,ref):
    return float((value-ref).abs().sum()/ref.abs().sum().clamp_min(1e-20))


def receiver_selection(ctx,hit,groups):
    state=ctx.mats.states[ctx.G.PMAT]
    material=state[:,:24].reshape(ctx.N,3,8)
    lambert=(material[:,:,1:]==0).all((1,2))&(material[:,:,0]>0).any(1)
    lambert &= (state[:,53:68]==1).all(1)
    candidates=np.flatnonzero(np.isin(ctx.G.PSID,[0,1,2,3,4,7,8])&lambert)
    hh=hit.reshape(ctx.N,NB*KA)
    sides={}
    for name,patches in groups.items():
        priority=np.isin(hh[candidates],patches).sum(1)
        ordered=np.lexsort((candidates,-priority))
        assert int((priority>0).sum())>=RECEIVERS,(name,len(ordered),int((priority>0).sum()))
        sides[name]=candidates[ordered[:RECEIVERS]]
    return sides


def native(ctx,hit,patches,receiver,stageA):
    rand=ctx.u_state_np[:,0].T.copy()
    bins=np.arange(NB*KA,dtype=np.int64)//KA
    q=rand.copy()
    q[:,2]=(bins//16+rand[:,2])*.25
    q[:,3]=(bins%16+rand[:,3])/16
    w=q[:,2]*(2*math.pi/(NB*KA))
    np.testing.assert_allclose(w,model86.ray_weights(),rtol=2e-7)
    ix=(receiver[:,None]*NB*KA+np.arange(NB*KA)).ravel()
    matched=np.searchsorted(stageA["pin_slot"],ix).clip(max=len(stageA["pin_slot"])-1)
    on=np.isin(hit[ix],patches)
    assert np.array_equal(stageA["pin_slot"][matched[on]],ix[on])
    src=np.where(on,hit[ix],-1)
    coord=np.zeros((len(ix),4),np.float32)
    sender_bin=np.zeros(len(ix),np.int64)
    ref=np.zeros((2,len(ix),3),np.float32)
    coord[on]=stageA["pin_coord"][matched[on]]
    sender_bin[on]=stageA["pin_bin"][matched[on]]
    ref[:,on]=stageA["pin_ref"][:,matched[on]]
    return dict(q=np.tile(q,(len(receiver),1)),bn=np.tile(bins,len(receiver)),ww=np.tile(w,len(receiver)),
                src=src,sq=coord,sb=sender_bin,ref=ref)


def trace_bank(ctx,receiver,patches,cfg,sss,seed,draws):
    b,q=map(np.concatenate,zip(*(rows(ctx,p,BANK,seed+j*173,False)[:2] for j,p in enumerate(receiver))))
    pid=np.repeat(receiver,NB*BANK)
    src=np.full(len(pid),-1,dtype=np.int32)
    coord=np.zeros((len(pid),4),np.float32)
    sender_bin=np.zeros(len(pid),np.int64)
    ref=np.zeros((2,len(pid),3),np.float32)
    for start in range(0,len(pid),LANES):
        section=slice(start,start+LANES)
        p=U(np.ascontiguousarray(pid[section],dtype=np.uint32))
        u,v,z,f=(F(np.ascontiguousarray(a,dtype=np.float32)) for a in q[section].T)
        t,bv,n=ctx.patch_frame(p)
        point,nn,_=ctx.patch_point(p,u,v)
        az=(2*f-1)*math.pi
        h=dr.sqrt(dr.maximum(1-z*z,0.))
        w=t*(h*dr.cos(az))+bv*(h*dr.sin(az))+n*z
        ok=dr.dot(w,nn)>1e-3
        ray=mi.Ray3f(point+1e-4*nn,w)
        si=ctx.scene.ray_intersect(ray,ok)
        valid=ok&si.is_valid()&(si.to_local(-w).z>1e-6)
        sid=ctx.shape_id(si)
        hit,bins=ctx.patch_bin(si,sid,-w)
        hh,bb,vv=as_columns(hit,bins,valid).T.astype(np.int32)
        ix=np.flatnonzero(vv.astype(bool)&np.isin(hh,patches))
        if not len(ix):
            continue
        idx=U(ix.astype(np.uint32))
        gsi=dr.gather(mi.SurfaceInteraction3f,si,idx)
        gw=-dr.gather(mi.Vector3f,w,idx)
        gh=dr.gather(U,hit,idx)
        ta,bi,no=ctx.patch_frame(gh)
        a0,a1=ctx.subcoord(gsi,gh)
        query=as_columns(a0,a1,dr.dot(gw,no),(dr.atan2(dr.dot(gw,bi),dr.dot(gw,ta))+math.pi)/(2*math.pi))
        query[:,:2]=query[:,:2].clip(0,1)
        out,viol=response(ctx,ray,si,sid,ix,cfg,sss,draws,seed+start*11)
        assert not np.any(viol),viol
        src[start+ix]=hh[ix]
        coord[start+ix]=query
        sender_bin[start+ix]=bb[ix]
        ref[:,start+ix]=out
    return dict(q=q,bn=b,ww=q[:,2]*(2*math.pi/(NB*BANK)),src=src,sq=coord,sb=sender_bin,ref=ref)


def retrace_scalar_and_function(ray,scalar,function):
    src,xyz,b=tensor(ray["src"]),tensor(ray["sq"]),tensor(ray["sb"],torch.long)
    values=torch.zeros(2,len(src),3,device=DEV)
    for j,p in enumerate(function["patches"]):
        k=src==int(p)
        if k.any():
            values[0,k]=evaluate(xyz[k],b[k],tensor(scalar["coeff"][j]),BASES["A0_scalar"])
            values[1,k]=evaluate(xyz[k],b[k],tensor(function["coeff"][j]),BASES[FUNC])
    return values


def receiver_tensors(ray,ns,per):
    q=tensor(ray["q"]).view(ns,NB*per,4)
    b=tensor(ray["bn"],torch.long).view(ns,NB*per)
    w=tensor(ray["ww"]).reshape(ns,NB*per,1)
    return dense(q,b,R),dense(q,b,SPATIAL),b,w


def receiver_quadrature():
    b,q,_=rows(None,None,1024,1262929,False)
    X=dense(tensor(q),tensor(b,torch.long),R).double()
    J=X*(tensor(q[:,2]).double()*(2*math.pi/len(q))).sqrt()[:,None]
    g=J.T@J
    compare=J.T@(J@torch.ones((g.shape[0],3),device=DEV,dtype=g.dtype))
    zero=torch.linalg.solve(g,torch.zeros_like(compare))
    replay=torch.linalg.solve(g,compare)
    assert zero.abs().max()==0 and (replay-1).abs().max()<1e-10
    probes=dense(tensor(q),tensor(b,torch.long),SPATIAL).double()
    readout=(probes.T*(tensor(q[:,2]).double()*(2*math.pi/len(q))))@X
    return g,readout


def moments(Y,H,w):
    return H.transpose(-1,-2)@(Y*w)


def signed_share(y,w):
    return float((-y.clamp_max(0)*w).sum()/(y.abs()*w).sum().clamp_min(1e-20))


def band_moments(H,P,w,values,albedo,per,lanes):
    # Densely and natively use the same projected functional screen. Its
    # synthetic moment tests enforce zero, linearity and Gram conversion.
    y=values.view(values.shape[0],len(albedo),NB*per,3)
    a=albedo[None,:,None,:]
    h=min(per,lanes)
    if h!=per:
        ids=torch.arange(NB,device=DEV)[:,None]*per+torch.arange(h,device=DEV)[None,:]
        ids=ids.flatten()
        H,P,w,y=H[:,ids],P[:,ids],w[:,ids]*per/h,y[:,:,ids]
    return moments(y,H,w),moments(y,P,w)*a/math.pi


def pair_cover(ray,reference,ns,src_ids):
    bin_id=ray["bn"].reshape(ns,-1)
    orig=ray["src"].reshape(ns,-1)
    local=np.searchsorted(src_ids,orig).clip(0,max(len(src_ids)-1,0))
    code=(np.arange(ns)[:,None]*NB+bin_id)*len(src_ids)+local
    w=ray["ww"].reshape(ns,-1)*reference.mean(0).reshape(ns,-1,3).sum(2)
    positive=(orig>=0)&(w>0)
    return np.bincount(code[positive],weights=w[positive],minlength=ns*NB*len(src_ids)),np.unique(code[orig>=0])


def rank_report(H,w,on):
    full=torch.linalg.svdvals(H.double()*w.double().sqrt())
    lit=torch.linalg.svdvals(H.double()*w.double().sqrt()*on[...,None])
    out={}
    for key,v in (("all_native_queries",full),("native_queries_with_selected_source_hit",lit)):
        rank=(v>v[:,:1]*1e-8).sum(-1)
        out[key]=dict(min=int(rank.min()),median=float(rank.float().median()),max=int(rank.max()),
                      worst_full_condition=float((v[:,0]/v[:,-1].clamp_min(1e-20)).max()))
    return out


def query_hash(ray):
    digest=hashlib.sha256()
    for key in ("src","bn","sb","q","sq"):
        digest.update(ray[key].tobytes())
    return digest.hexdigest()


def cohort(ctx,hit,stageA,fit_tables,src_ids,recv,cfg,sss,seed,quadrature):
    src_ids=np.sort(src_ids)
    a0,func=fit_tables
    albedo=tensor(ctx.mats.states[ctx.G.PMAT[recv]][:,[0,8,16]],torch.float32)
    gram_matrix,diff=quadrature
    a=native(ctx,hit,src_ids,recv,stageA)
    hn,pn,bn,wn=receiver_tensors(a,len(recv),KA)
    native_pred=retrace_scalar_and_function(a,a0,func)
    native_ref=tensor(a["ref"]).mean(0)
    native_banks=torch.cat((native_ref[None],native_pred),0)
    mn,n=band_moments(hn,pn,wn,native_banks,albedo,KA,KA)
    # B scalar comparator broadcasts a native per-bin receiver mean in area.
    mask=torch.nn.functional.one_hot(bn,NB).float()
    mass=wn.transpose(-1,-2)@mask
    scalar=(mask.transpose(-1,-2)@(native_pred[0].view(len(recv),-1,3)*wn)
            /mass.transpose(-1,-2).clamp_min(1e-12))
    scalar_native=moments(mask@scalar,pn,wn)*albedo[:,None,:]/math.pi
    ranks=rank_report(hn,wn,tensor(a["src"]>=0).reshape(len(recv),-1))
    _,known=pair_cover(a,a["ref"],len(recv),src_ids)

    moments_by_half=[]
    integrated_by_half=[]
    moments64=[]
    coverage=[]
    audit=[]
    construction_split=[]
    repetitions=2 if sss else 8
    for half in range(2):
        sm=0
        sn=0
        low=0
        seen=0
        for k in range(repetitions):
            rr=trace_bank(ctx,recv,src_ids,cfg,sss,seed+1000003*half+172279*k,128)
            Z=tensor(rr["ref"])
            y=Z.mean(0)
            observed=retrace_scalar_and_function(rr,a0,func)
            values=torch.cat((y[None],observed),0)
            hs,ps,_,ws=receiver_tensors(rr,len(recv),BANK)
            mm,nn=band_moments(hs,ps,ws,values,albedo,BANK,BANK)
            l,_=band_moments(hs,ps,ws,values,albedo,BANK,BANK//2)
            ref_half=moments(Z.view(2,len(recv),NB*BANK,3),ps,ws)*albedo[None,:,None,:]/math.pi
            construction_split.append(relative(*ref_half))
            count,_=pair_cover(rr,rr["ref"],len(recv),src_ids)
            seen=seen+count
            sm=sm+mm/repetitions
            sn=sn+nn/repetitions
            low=low+l/repetitions
            audit.append(dict(seed=seed+1000003*half+172279*k,hits=int((rr["src"]>=0).sum()),hash=query_hash(rr)))
        moments_by_half.append(sm)
        integrated_by_half.append(sn)
        moments64.append(low)
        coverage.append(seen)
    mh0,mh1=moments_by_half
    dm=(mh0+mh1)/2
    d0,d1=integrated_by_half
    delivered=(d0+d1)/2
    # An independent, dedicated held relation bank is used for pointwise
    # incident reconstruction, leaving the composition estimands paired.
    rr=trace_bank(ctx,recv,src_ids,cfg,sss,seed+7733299,128)
    hs,_,_,ws=receiver_tensors(rr,len(recv),BANK)
    truth=tensor(rr["ref"]).mean(0).view(len(recv),NB*BANK,3)
    wseen=coverage[0]+coverage[1]
    def expansion(m):
        return torch.linalg.solve(gram_matrix,m.double()).float()

    # The physical Lambert test function lies in the receiver space.
    # Use an independent basis quadrature for its analytical readout.
    def measurements(m,g):
        coeff=expansion(m)
        projected=hs@coeff
        decoded=diff@coeff.double()*albedo[:,None,:]/math.pi
        return dict(next_l1=relative(decoded,delivered[0]), moment_l1=relative(m,dm[0]),
                independent_point_l1=relative(projected*ws,truth*ws),
                projection_action_roundoff=relative(decoded,g),signed_share=signed_share(projected,ws))

    a0_score=relative(scalar_native,delivered[0])
    outcomes={key:measurements(m,g) for key,m,g in
              (("B0",dm[0],delivered[0]),("B1",mn[0],n[0]),("B2",dm[2],delivered[2]),("B3",mn[2],n[2]))}
    half_split=relative(d0[0],d1[0])
    gain_dense=a0_score-outcomes["B2"]["next_l1"]
    gain_native=a0_score-outcomes["B3"]["next_l1"]
    convergence=relative((moments64[0][0]+moments64[1][0])/2,dm[0])
    arrays=dict(patch=recv,ref=delivered[0].cpu().numpy(),scalar=scalar_native.cpu().numpy(),
                B1=n[0].cpu().numpy(),B2=delivered[2].cpu().numpy(),B3=n[2].cpu().numpy())
    return dict(receiver_patches=recv.tolist(),receiver_coefficients=R.size,receiver_gram_condition=float(torch.linalg.cond(gram_matrix)),
                reference_split=half_split,nested64_vs128_moment_l1=convergence,ref_samples_per_half=NB*BANK*repetitions,
                dense_uncovered_flux_share=float(1-wseen[known].sum()/max(wseen.sum(),1e-20)),
                native_selected_hits=int((a["src"]>=0).sum()), native_rank=ranks,
                physical_draw_split_max=max(construction_split),native_angular_fit_error=
                relative(native_pred[1]*wn.reshape(-1,1),native_ref*wn.reshape(-1,1)),
                scalar_next_l1=a0_score,gain_dense=gain_dense,gain_native=gain_native,arms=outcomes,
                native_geometry_hash=query_hash(a),dense_geometry_banks=audit,held_geometry_hash=query_hash(rr)),arrays


def case(root,tag):
    start=time.perf_counter()
    stage=read(root/"physical"/f"{tag}.npz")
    ctx,cfg,sss=make(tag)
    relation=capture(ctx)
    hit,b,_=ctx.state_rays()
    assert np.array_equal(relation.hit,hit) and np.array_equal(relation.bn[relation.loc],b[relation.loc])
    group=json.loads(str(stage["meta"]))["groups"]
    stress=np.asarray(group["sphere" if sss else "panel"])
    broad=np.concatenate([v for k,v in group.items() if k not in ("sphere","panel")])
    groups={"stress":stress,"opaque":broad}
    receiving=receiver_selection(ctx,hit,groups)
    f0=read(root/"fits"/tag/"A0_scalar.npz")
    f1=read(root/"fits"/tag/f"{FUNC}.npz")
    quadrature=receiver_quadrature()
    all_out={}
    for j,(name,p) in enumerate(groups.items()):
        out,data=cohort(ctx,hit,stage,(f0,f1),p,receiving[name],cfg,sss,
                        1265521+PRIMARY.index(tag)*1207723+137743*j,quadrature)
        all_out[name]=out
        npz_write(root/"plots"/f"composition_{tag}_{name}.npz",**data)
        print(tag,name,"split",round(out["reference_split"],3),"B3",round(out["arms"]["B3"]["next_l1"],3),flush=True)
    all_out["case_s"]=time.perf_counter()-start
    return all_out


def gate(cases):
    records={}
    for tag,row in cases.items():
        a=row["stress"]
        op=row["opaque"]
        p=a["reference_split"]<=.10 and op["reference_split"]<=.10
        checks=dict(precision=p,dense_gain=a["gain_dense"]>0,
                    gain_retained=a["gain_native"]>=.5*a["gain_dense"],
                    absolute=a["arms"]["B3"]["next_l1"]<=.20,
                    opaque=op["arms"]["B3"]["next_l1"]<=op["scalar_next_l1"]+.03)
        records[tag]=checks
    # A qualified physical contradiction is sufficient for the required
    # conjunction even if a different fixture does not qualify.
    fail=any(v["precision"] and not all(v.values()) for v in records.values())
    complete=all(all(v.values()) for v in records.values())
    result="PASS" if complete else ("STOP_NATIVE_COMPOSITION" if fail else "INCONCLUSIVE_REFERENCE")
    return dict(stage="B",result=result,checks=records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    configure()
    assert json.loads((a.root/"decisionA.json").read_text())["selected"]==FUNC
    cases={}
    for tag in PRIMARY:
        path=a.root/f"stageB_{tag}.json"
        if not path.exists():
            json_write(path,case(a.root,tag))
        cases[tag]=json.loads(path.read_text())
    decision=gate(cases)
    json_write(a.root/"decisionB.json",decision)
    print(decision["result"],flush=True)
