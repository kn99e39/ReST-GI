"""Fixed area-source transport using the WL118J probe event contract."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ecro_high118e"))
import trace118e as T

T.configure("bmw")
sys.path.insert(0, str(HERE.parent/"ecro_mis118j"))
import mis118j as J
import gen114a as G

mi, dr, U = T.mi, T.dr, T.U
DEPTH = 95


def direct(scene, emitter, si, xy, active):
    ds, weight = emitter.sample_direction(si, xy, active)
    valid = active & (ds.pdf > 0)
    clear = valid & ~scene.ray_test(si.spawn_ray_to(ds.p), valid)
    return ds, dr.select(clear, weight, 0.), clear


def probe(lr, emitter, ray, rng, origin, initial, arm):
    """The sampled scatter at probe vertex 1 owns no light; 2 is Single Flight."""
    ctx, scene = lr.ctx, lr.scene
    si, _, _, valid = ctx.surface(ray, initial)
    accepted = mi.Bool(initial & valid & (dr.norm(si.p-origin) < 1e-3))
    dr.eval(accepted)
    active = accepted & (si.wi.z > 1e-6)
    bs, weight = si.bsdf().sample(ctx.bctx, si, rng.next_float32(),
                                   mi.Point2f(rng.next_float32(), rng.next_float32()), active)
    active &= (bs.pdf > 0) & (dr.max(weight) > 0)
    ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
    use_hit, use_nee = arm!="nee", arm!="bsdf"
    balances = arm=="mis"
    reject = mi.BSDFFlags.Delta | mi.BSDFFlags.Null
    lanes = dr.width(active)

    def cond(ray, active, throughput, rng, k, eligible, point, pdf, single, higher, light, hit_total):
        return active & (k<=DEPTH+use_hit)

    def step(ray, active, throughput, rng, k, eligible, point, pdf, single, higher, light, hit_total):
        si = scene.ray_intersect(ray, active)
        if use_hit:
            hit = active & eligible & si.is_valid()
            hit &= si.emitter(scene, hit) == emitter
            prev = dr.zeros(mi.Interaction3f)
            prev.p = point
            sample = mi.DirectionSample3f(scene,si,prev)
            light_pdf = emitter.pdf_direction(prev,sample,hit)
            mis = J.mis_w(dr,pdf,light_pdf,"bal") if balances else 1.
            term = dr.select(hit, throughput*emitter.eval(si, hit)*mis, 0.)
            hit_total += term
            single += dr.select(k==3,term,0.)
            higher += dr.select(k>3,term,0.)
        sid = ctx.shape_id(si)
        patch, front = ctx.patch_of(si,sid,-ray.d)
        si.n = dr.select(front,si.n,-si.n)
        si.sh_frame = mi.Frame3f(dr.select(front,si.sh_frame.n,-si.sh_frame.n))
        si.wi = si.to_local(-ray.d)
        active &= si.is_valid() & (patch>=0) & (si.wi.z>1e-6) & (k<=DEPTH)
        material = si.bsdf()
        xy = mi.Point2f(rng.next_float32(), rng.next_float32())
        if use_nee:
            ds, weight, clear = direct(scene,emitter,si,xy,active)
            wo = si.to_local(ds.d)
            assign = clear & (wo.z>1e-6)
            wo = dr.select(assign,wo,mi.Vector3f(0,0,1))
            if balances:
                f, pb = material.eval_pdf(ctx.bctx,si,wo,assign)
                value = f * J.mis_w(dr,ds.pdf,pb,"bal")
            else:
                value = material.eval(ctx.bctx,si,wo,assign)
            term = dr.select(assign, throughput*value*weight, 0.)
            light += term
            single += dr.select(k==2,term,0.)
            higher += dr.select(k>2,term,0.)
        next_active = active & ((k<DEPTH) | use_hit)
        bs, w = material.sample(ctx.bctx,si,rng.next_float32(),
                                mi.Point2f(rng.next_float32(),rng.next_float32()),next_active)
        next_active &= (bs.pdf>0) & (dr.max(w)>0)
        eligible = next_active & ~mi.has_flag(bs.sampled_type,reject) & (bs.wo.z>1e-6)
        next_ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
        return (next_ray,next_active,throughput*dr.select(next_active,w,0.),rng,k+1,eligible,
                mi.Point3f(si.p),mi.Float(bs.pdf),single,higher,light,hit_total)

    state = (ray,active,dr.select(active,weight,0.),rng,dr.full(U,2,lanes),
             dr.full(mi.Bool,False,lanes),mi.Point3f(si.p),mi.Float(bs.pdf),*(mi.Color3f(0) for _ in range(4)))
    return (*dr.while_loop(state,cond,step,mode="symbolic")[8:],accepted)


def targets(lr, emitter, spp, seed, arm, slots=None, batch=4):
    """Accumulate in double precision per slot; proposals and acceptances stay separate."""
    count = lr.N*T.P.NB if slots is None else len(slots)
    slots = np.arange(count,dtype=np.int64) if slots is None else np.asarray(slots)
    nsum = np.zeros(count,np.int64)
    values = [np.zeros((count,3),np.float64) for _ in range(2)]
    maximum = np.zeros(count,np.float32)
    strategies = np.zeros(2)
    for index, start in enumerate(range(0,spp,batch)):
        b = min(batch,spp-start)
        rng = mi.PCG32(size=b*count,initstate=dr.opaque(mi.UInt64,seed*1000003+index),initseq=mi.UInt64(0))
        ray,origin,ok = J.initial_multi(T,lr.ctx,np.tile(slots,b),rng)
        two, later, light, hit, accepted = probe(lr,emitter,ray,rng,origin,ok,arm)
        dr.eval(two,later,light,hit,accepted)
        nsum += np.asarray(accepted).reshape(b,count).sum(0)
        t2, th = [T.rgb(x).reshape(b,count,3) for x in (two,later)]
        assert (t2>=0).all() and (th>=0).all() and np.isfinite(t2).all() and np.isfinite(th).all()
        values[0] += t2.sum(0,dtype=np.float64); values[1] += th.sum(0,dtype=np.float64)
        maximum = np.maximum(maximum,(t2+th).sum(2).max(0))
        strategies += [np.asarray(dr.sum(dr.sum(v))).item() for v in (light,hit)]
    means = [(v/np.maximum(nsum[:,None],1)).astype(np.float32) for v in values]
    total = sum(float(x.sum()) for x in values)
    closure = abs(total-strategies.sum())/max(total,1e-30)
    assert closure<2e-6, (total,strategies,closure)
    return dict(f2=means[0],fhF=means[1],counts=nsum,maximum=maximum,strategy_rgb=strategies,closure=closure)


def source(lr, emitter, samples, seed, points=None, batch=16):
    """Inherited cosine/solid-angle source-bin measure, sampled independently of targets."""
    ctx, ps = lr.ctx, T.P.PSRC
    if points is None:
        points = np.arange(lr.N)
    accum = np.zeros((lr.N*T.P.NB,3),np.float64)
    pids = U(np.repeat(points,ps).astype(np.uint32))
    indices = pids*ps + dr.tile(dr.arange(U,ps),len(points))
    p,nn,(t,v,n) = ctx.patch_point(pids,dr.gather(T.P.F,ctx.UP[0],indices),dr.gather(T.P.F,ctx.UP[1],indices))
    width = len(points)*ps
    for i, done in enumerate(range(0,samples,batch)):
        b = min(batch,samples-done)
        dr.eval(p,nn,t,v,n)
        pt,ng,tx,ty,nz,pid = [dr.tile(x,b) for x in (p,nn,t,v,n,pids)]
        si = dr.zeros(mi.Interaction3f,width*b)
        si.p = pt+ng*1e-4
        si.n = ng
        rng = T.rng_for(width*b,seed,i)
        ds, weight, clear = direct(lr.scene,emitter,si,mi.Point2f(rng.next_float32(),rng.next_float32()),mi.Bool(True))
        cs = dr.dot(ds.d,ng)
        rgb = T.rgb(dr.select(clear & (cs>1e-6),weight*cs,0.))
        bn = ctx.bin_of(dr.dot(ds.d,tx),dr.dot(ds.d,ty),dr.dot(ds.d,nz))
        sl = np.asarray(pid*T.P.NB+bn)
        for c in range(3):
            accum[:,c] += np.bincount(sl,weights=rgb[:,c],minlength=len(accum))
    return (accum.reshape(lr.N,T.P.NB,3)/(samples*ps)).astype(np.float32)
