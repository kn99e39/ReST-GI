
"""Physical WL121 optic -> first room -> Lambert -> second room qualification.

Exact deterministic Fresnel branches transfer between independent moment
states. Candidate application is sparse GPU multiplication, with the sampled
rays discarded after construction. Direct and exact-transfer controls are
executed on independent held banks.
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as fn

from backend125 import configure, environment, json_write, npz_write, sync
from state125 import COUNTS, Boundary, decode, fit_boundary, moment, reconstruct, stencil, transfer

import eval121 as E
import geom121 as G
import layout121 as L
import op122 as P
import rep121 as R
import stageb122 as SB

ARMS=("coarse","native","refined","fixed","ibft2","ibft4")
LEVEL=4


def layout(body,shape,center):
    lay=L.ObjectLayout(shape,center,"E")
    lay.NZ//=2
    lay.NPHI//=2
    lay.NB=lay.NZ*lay.NPHI
    lay.NCELL=lay.NP*lay.NB
    return lay


def optics(body,lay,per,seed):
    # Area × solid angle samples, with the original true-normal cosine.
    ix=torch.arange(lay.NCELL,device=G.DEV).repeat_interleave(per)
    q=torch.rand((len(ix),4),dtype=G.DT,device=G.DEV,generator=R.gen(seed))
    pid=ix//lay.NB
    pp,nn,face=lay.patch_point(pid,q[:,0],q[:,1])
    om=lay.bin_dir(pid,ix%lay.NB,q[:,2],q[:,3])
    valid=G.dot(om,nn).clamp_min(0)
    measure=lay.PA[pid]*(2*math.pi/lay.NB/per)*valid
    edges=[]
    best=torch.zeros_like(measure)
    guide=torch.zeros(len(ix),7,device=G.DEV,dtype=G.DT)
    for l in R.chunks(len(ix),1<<17):
        for _,oo,ww,tau in G.object_exits(body,pp[l],face[l],-om[l],R.gen(seed+l.start+3)):
            ff,u,v,_=G.room_hit(oo,ww,None)
            ok=(ff>=0)&(tau>1e-9)&(valid[l]>0)
            improve=ok&(tau>best[l])
            features=torch.cat((fn.one_hot(ff.clamp_min(0),5),u[:,None]/3,v[:,None]/3),dim=1)
            guide[l]=torch.where(improve[:,None],features,guide[l])
            best[l]=torch.where(improve,tau,best[l])
            edge=torch.nonzero(ok).flatten()
            if len(edge):
                edges.append((edge+l.start,ff[edge],u[edge],v[edge],tau[edge]))
    return ix,q,measure,edges,guide.reshape(lay.NCELL,per,-1)


def room_bank(body,per,seed):
    f0,iu,iv=SB.room_cells(LEVEL)
    ix=torch.arange(len(f0),device=G.DEV).repeat_interleave(per)
    g=R.gen(seed)
    uv=torch.rand((len(ix),2),device=G.DEV,dtype=G.DT,generator=g)
    step=G.LEVELS[LEVEL]
    edges=[]
    guide=torch.zeros((len(ix),7),device=G.DEV,dtype=G.DT)
    for l in R.chunks(len(ix),1<<18):
        c=ix[l]
        face=f0[c]
        u=(iu[c]+uv[l,0])*step
        v=(iv[c]+uv[l,1])*step
        origin,direction,w,_=SB.lambert(body,face,u,v,g,"miss_S")
        fr,ur,vr,_=G.room_hit(origin,direction,None)
        ok=(fr>=0)&(w>0)
        feat=torch.cat((fn.one_hot(fr.clamp_min(0),5),ur[:,None]/3,vr[:,None]/3),dim=1)
        guide[l]=torch.where(ok[:,None],feat,0.)
        keep=torch.nonzero(ok).flatten()
        edges.append((keep+l.start,fr[keep],ur[keep],vr[keep],w[keep]))
    return ix,uv.repeat(1,2),uv.new_full((len(ix),),step*step/per),edges,guide.reshape(len(f0),per,-1)


def room_stencil(mode,ix,xy,b):
    if mode=="refined":
        a=(4*xy[:,0]).floor().long().clamp(max=3)
        c=(xy[:,1]>=.5).long()
        return (ix*8+a+c*4)[:,None],torch.ones_like(xy[:,:1])
    return stencil(mode,ix,xy,b)


def targets(mode,edges,b):
    for lane,face,u,v,gain in edges:
        idx,uv=P.room_local(face,u,v,LEVEL)
        yield lane,room_stencil(mode,idx,uv.repeat(1,2),b),gain


def build(mode,b0,b1,n0,n1,trace0,trace1):
    def make(bank,b,n,room):
        ix,q,w,edges,_=bank
        ids=room_stencil(mode,ix,q,b) if room else stencil(mode,ix,q,b)
        return transfer(ids,targets(mode,edges,b1),n,n1,w)
    return make(trace0,b0,n0,False),make(trace1,b1,n1,True)


def encode(lay,mode,b,src,n):
    pid=src["pid"]
    direction=lay.bin_of(pid,src["om"])
    port=pid*lay.NB+direction
    q=P.canon_in(lay,pid,direction,src["p"],src["om"])
    i,j=stencil(mode,port,q,b)
    return moment(i,j,src["phi"][:,None],n)


def image_grid(res):
    f=[]
    u=[]
    v=[]
    areas=[]
    subset=[]
    for i,(x,y) in enumerate(G.FACE_SIZE):
        nx=round(res*x/3)
        ny=round(res*y/3)
        b,a=torch.meshgrid((torch.arange(ny,device=G.DEV,dtype=G.DT)+.5)*y/ny,
                           (torch.arange(nx,device=G.DEV,dtype=G.DT)+.5)*x/nx,indexing="ij")
        lo=sum(len(x) for x in f)
        subset.append((slice(lo,lo+nx*ny),(ny,nx),nx,ny))
        u.append(a.flatten())
        v.append(b.flatten())
        f.append(torch.full((nx*ny,),i,device=G.DEV,dtype=torch.long))
        areas.append(a.new_full((nx*ny,),x*y/nx/ny))
    return torch.cat(f),torch.cat(u),torch.cat(v),torch.cat(areas),subset


def pixels(acc,face,u,v,flux,grid):
    for j,((ss,_,nx,ny),(sx,sy)) in enumerate(zip(grid[-1],G.FACE_SIZE)):
        mask=face==j
        inds=(u[mask]*nx/sx).long().clamp(0,nx-1)
        inds+=(v[mask]*ny/sy).long().clamp(0,ny-1)*nx
        acc[ss].index_add_(0,inds,flux[mask])


def room_emit(body,face,u,v,flux,g):
    o,d,w,_=SB.lambert(body,face,u,v,g,"miss_S")
    ff,ur,vr,_=G.room_hit(o,d,None)
    keep=(ff>=0)&(w>0)
    return ff[keep],ur[keep],vr[keep],(w*flux)[keep]


def direct_reference(body,lay,light,n,seed,grid):
    a,b=[grid[3].new_zeros(len(grid[0])) for _ in range(2)]
    g=R.gen(seed+153)
    emitted=0.
    for ch in R.chunks(n,1<<18):
        n_=ch.stop-ch.start
        src=R.source_dense(lay,light,n_,seed+ch.start)
        val=src["phi"]*(n_/n)
        emitted+=float(val.sum())
        for _,oo,ww,tau in G.object_exits(body,src["p"],src["face"],-src["om"],g):
            ff,u,v,_=G.room_hit(oo,ww,None)
            ok=(ff>=0)&(tau>1e-9)
            args=(ff[ok],u[ok],v[ok],(tau*val)[ok])
            pixels(a,*args,grid)
            pixels(b,*room_emit(body,*args,g),grid)
    return a/grid[3],b/grid[3],emitted


def exact_encoded(body,bank,mode,b,dec,grid,seed):
    ix,q,measure,edges,_=bank
    ids,w=stencil(mode,ix,q,b)
    val=reconstruct(ids,w,dec).flatten()*measure
    a,c=[grid[3].new_zeros(len(grid[0])) for _ in range(2)]
    g=R.gen(seed)
    for lane,ff,u,v,tau in edges:
        args=(ff,u,v,val[lane]*tau)
        pixels(a,*args,grid)
        pixels(c,*room_emit(body,*args,g),grid)
    return a/grid[3],c/grid[3]


def read_room(mode,b,nodal,grid):
    ff,u,v,_,_=grid
    out=[]
    for ch in R.chunks(len(ff),1<<18):
        idx,xy=P.room_local(ff[ch],u[ch],v[ch],LEVEL)
        ids,w=room_stencil(mode,idx,xy.repeat(1,2),b)
        out.append(reconstruct(ids,w,nodal).flatten())
    return torch.cat(out)


def blur(x,grid):
    # Original 1 cm disk estimand, rasterized symmetrically using physical spacing.
    out=torch.empty_like(x)
    for (sl,shape,nx,ny),(sx,sy) in zip(grid[-1],G.FACE_SIZE):
        kx=math.ceil(.01/(sx/nx))
        ky=math.ceil(.01/(sy/ny))
        yy,xx=torch.meshgrid(torch.arange(-ky,ky+1,device=x.device),
                             torch.arange(-kx,kx+1,device=x.device),indexing="ij")
        ker=(((xx*sx/nx)**2+(yy*sy/ny)**2)<=(.01**2+1e-16)).to(x.dtype)
        ker=ker/ker.sum()
        m=x[sl].reshape(1,1,*shape)
        out[sl]=fn.conv2d(fn.pad(m,(kx,kx,ky,ky),mode="replicate"),ker[None,None]).flatten()
    return out


def score(x,r1,r2,area,mask):
    a,b,y,w=x[mask],r1[mask],r2[mask],area[mask]
    if not len(a) or float(((b+y)*w).sum())<1e-18:
        return None
    r=(b+y)*.5
    n=(r*w).sum()
    en=(b*y*w).sum().clamp_min(1e-30)
    sq=((a-b)*(a-y)*w).sum()/en
    return dict(l1=float(((a-r).abs()*w).sum()/n),cross_sq=float(sq),
                split=float(((b-y).abs()*w).sum()/(2*n)),flux_ratio=float((a*w).sum()/n),
                peak_amp=float(a.max()/r.max().clamp_min(1e-20)))


def region_scores(name,light,x,r1,r2,grid):
    ff,u,v,ar,_=grid
    scores={"all":score(x,r1,r2,ar,torch.ones_like(ff).bool())}
    for roi in E.ROIS[name]:
        if E.roi_applies(name,roi,light):
            mask=E.roi_test(name,roi,light,ff,u,v)
            one=score(x,r1,r2,ar,mask)
            if one is not None:
                indices=torch.nonzero(mask).flatten()
                ip=indices[x[mask].argmax()]
                ir=indices[((r1+r2)[mask]).argmax()]
                one["candidate_peak"]=[int(ff[ip]),float(u[ip]),float(v[ip])]
                one["reference_peak"]=[int(ff[ir]),float(u[ir]),float(v[ir])]
                one["peak_distance_m_on_same_face"]=float(torch.hypot(u[ip]-u[ir],v[ip]-v[ir])) if ff[ip]==ff[ir] else None
            scores[roi]=one
    return scores


def through_focal(x,read,grid):
    """Original WL121 VTL camera paths applied to the component field."""
    sample=torch.zeros_like(read["u"])
    for j,((sl,_,nx,ny),(u_max,v_max)) in enumerate(zip(grid[-1],G.FACE_SIZE)):
        sel=read["face"]==j
        a=(read["u"][sel]*nx/u_max).long().clamp(0,nx-1)
        b=(read["v"][sel]*ny/v_max).long().clamp(0,ny-1)
        sample[sel]=x[sl][a+b*nx]
    return torch.zeros(read["res"]**2,dtype=G.DT,device=G.DEV).index_add_(0,read["pix"],sample*read["w"])

def report_for(root,name,edit,res,nref,nsrc,pc,pr):
    start=time.perf_counter()
    shape,center,kind,*_=E.OBJECTS[name]
    center=np.array(center,dtype=float)
    if edit:
        center+=np.array((.09,0,-.06))
    body=G.sphere_body(center,kind) if shape=="sphere" else G.lens_body(center,kind)
    lay=layout(body,shape,center)
    grid=image_grid(res)
    tag=name+("_edit" if edit else "")
    nroom=R.n_room_cells(LEVEL)
    g0=optics(body,lay,64,1250800)
    g1=room_bank(body,24,1250801)
    ib=fit_boundary(g0[1].reshape(lay.NCELL,64,4),g0[-1])
    rb=fit_boundary(g1[1].reshape(nroom,24,4),g1[-1])
    directory=root/"optical"
    directory.mkdir(parents=True,exist_ok=True)
    npz_write(directory/f"boundary_{tag}.npz",obj=ib.index.cpu(),obj_cut=ib.threshold.cpu(),
              room=rb.index.cpu(),room_cut=rb.threshold.cpu())
    guide_sec=time.perf_counter()-start
    del g0,g1
    tb=time.perf_counter()
    bank0=optics(body,lay,pc,1250810)
    bank1=room_bank(body,pr,1250811)
    held=optics(body,lay,pc*2,1250820)
    quadrature_sec=time.perf_counter()-tb
    # Held geometries use the same light identities. No basis selection reads them.
    cand=[E.lights("fixture")[0],*E.lights("heldout")]
    lights=[x for x in cand if E.roi_applies(name,"floor_caustic" if name!="LZ" else "focal",x)][:3]
    boundary_horizon=[]
    sources=[]
    reads=[]
    for li,l in enumerate(lights):
        src=R.source_dense(lay,l,nsrc,12520000+li)
        above=G.dot(src["om"],lay.PN[src["pid"]])>=0
        boundary_horizon.append(float(src["phi"][~above].sum()/src["phi"].sum()))
        t0=direct_reference(body,lay,l,nref,12520100+li,grid)
        t1=direct_reference(body,lay,l,nref,12520200+li,grid)
        refs=[tuple(blur(x,grid) for x in tt[:2]) for tt in (t0,t1)]
        sources.append((l,src,refs))
        if name=="LZ":
            reads.append(R.through_reads(body,E.read_camera(name,l),128))
    record=dict(workload=tag,center=center.tolist(),guide_seconds=guide_sec,
                quadrature_seconds=quadrature_sec,reference_draws=nref,
                source_draws=nsrc,construction_per_object_domain=pc,construction_per_room_cell=pr,
                resolution=res,lights=lights,below_patch_horizon_flux_fraction=boundary_horizon,results={})
    view={}
    def floor(x):
        sl,shape_,_,_=grid[-1][0]
        return x[sl].view(shape_).float().cpu().numpy()
    r=sources[0][2]
    view["ref0"]=floor((r[0][0]+r[1][0])*.5)
    view["ref1"]=floor((r[0][1]+r[1][1])*.5)
    if reads:
        for j in range(2):
            view[f"VTL_ref{j}"]=through_focal((r[0][j]+r[1][j])*.5,reads[0],grid).view(128,128).float().cpu().numpy()
    for mode in ARMS:
        k=COUNTS[mode]
        n0,n1=lay.NCELL*k,nroom*k
        sync()
        t=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        op0,op1=build(mode,ib,rb,n0,n1,bank0,bank1)
        sync()
        build_sec=time.perf_counter()-t
        transient=torch.cuda.max_memory_allocated()
        # Constant physical area per room cell; its lumped basis area is
        # measured by the independent room quadrature used to build stages.
        mu=op1.source_measure
        record["results"][mode]=mr=dict(build_seconds=build_sec,peak_allocated_bytes=transient,
              resident_bytes=op0.nbytes+op1.nbytes+(ib.nbytes+rb.nbytes if mode.startswith("ibft") else 0)
                  +(n0+2*n1)*8,
              domains=[lay.NCELL,nroom],coeff_per_domain=k,nnz=[op0.matrix._nnz(),op1.matrix._nnz()],
              results=[])
        moments=[]
        for i,(l,src,(ra,rbh)) in enumerate(sources):
            t=time.perf_counter()
            s=encode(lay,mode,ib,src,n0)
            sync()
            enc_time=time.perf_counter()-t
            moments.append(s)
            p=op0(s)
            q=op1(p)
            dec=decode(s,op0.source_measure)
            e0,e1=exact_encoded(body,held,mode,ib,dec,grid,1252500)
            pred=(read_room(mode,rb,decode(p,mu),grid),read_room(mode,rb,decode(q,mu),grid))
            info={"encode_seconds":enc_time,"encoded_flux_ratio":float(s.sum()/src["phi"].sum()),
                  "lost_source_projection_fraction":float(s[op0.source_measure==0].sum()/s.sum()),
                  "first_transferred_flux_ratio":float(p.sum()/s.sum()), "second_transferred_flux_ratio":float(q.sum()/p.sum()),
                  "metrics":[]}
            for j,(physical,proj) in enumerate(zip((e0,e1),pred)):
                exact=blur(physical,grid)
                x=blur(proj,grid)
                info["metrics"].append({"exact_transport_after_encoding":region_scores(name,l,exact,ra[j],rbh[j],grid),
                                        "represented_response":region_scores(name,l,x,ra[j],rbh[j],grid),
                                        "projection_difference":score(x,exact,exact,grid[3],torch.ones_like(x).bool())})
                if reads:
                    read=reads[i]
                    z=through_focal(x,read,grid)
                    a=through_focal(ra[j],read,grid)
                    b=through_focal(rbh[j],read,grid)
                    mask=read["cls"]==0
                    info["metrics"][-1]["VTL_component"]=score(z,a,b,torch.ones_like(z),mask)
                    if i==0:
                        view[f"VTL_{mode}{j}"]=z.view(128,128).float().cpu().numpy()
                if i==0:
                    view[f"{mode}{j}"]=floor(x)
                    view[f"{mode}_exact{j}"]=floor(exact)
            mr["results"].append(info)
        a,b=moments[:2]
        ref=op1(op0(a))+op1(op0(b))
        here=op1(op0(a+b))
        mr["superposition_rel"]=float((here-ref).abs().sum()/ref.abs().sum().clamp_min(1e-20))
        mr["zero_maximum"]=float(op1(op0(torch.zeros_like(a))).abs().amax())
        timing=[]
        for _ in range(7):
            sync()
            t=time.perf_counter()
            f=op1(op0(a))
            sync()
            timing.append(time.perf_counter()-t)
        mr["compose_seconds"]=timing
        del op0,op1
    record["seconds"]=time.perf_counter()-start
    npz_write(directory/f"{tag}_views.npz",**view)
    json_write(directory/f"{tag}.json",record)
    print(tag,round(record["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("case",choices=("S","LZ","O"))
    p.add_argument("--edit",action="store_true")
    p.add_argument("--res",type=int,default=384)
    p.add_argument("--reference",type=int,default=1<<22)
    p.add_argument("--source",type=int,default=1<<19)
    p.add_argument("--object",type=int,default=512)
    p.add_argument("--room",type=int,default=48)
    a=p.parse_args()
    configure()
    report_for(a.out,a.case,a.edit,a.res,a.reference,a.source,a.object,a.room)
