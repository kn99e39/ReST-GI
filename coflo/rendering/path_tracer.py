"""Camera path tracing with material-conditioned responses and transport-order AOVs."""

import drjit as dr
import mitsuba as mi

from ..geometry.visibility import RAY_EPSILON, visibility


CHANNELS = ("emission", "e1", "e2", "h", "learned", "repeated",
            "diffuse_glossy", "glossy_diffuse", "glossy_glossy", "surface_medium_surface")


def power(a, b):
    return dr.sqr(a)/dr.maximum(dr.sqr(a)+dr.sqr(b), 1e-30)


def trace_paths(scene, bind, source, ray, rng, depth, sphere=None, sphere_ptr=None, finite=False):
    """Trace camera rays; bind supplies the local response and its AOV family tag."""
    if sphere is not None and finite:
        raise ValueError("The mixed-measure finite-emitter/medium MIS contract is not qualified")
    out = [mi.Color3f(0) for _ in CHANNELS]
    last = dr.zeros(mi.SurfaceInteraction3f)
    beta,prev_pdf,alive = mi.Color3f(1),mi.Float(1),mi.Bool(True)
    roles = mi.UInt32(0)
    mask = [mi.Bool(False) for _ in range(4)]
    learned = mi.UInt32(0)
    last_medium_from_surface = mi.Bool(False)
    for order in range(1,depth+1):
        si=scene.ray_intersect(ray,alive)
        alive=alive & si.is_valid()
        hit_emitter=alive & dr.neq(si.emitter(scene,alive),None) if finite else mi.Bool(False)
        if finite:
            emission=si.emitter(scene,hit_emitter).eval(si,hit_emitter)
            if order>1:
                ds=mi.DirectionSample3f(scene,si,last)
                lp=scene.pdf_emitter_direction(last,ds,hit_emitter)
                emission=emission*power(prev_pdf,lp)
            value=dr.select(hit_emitter,beta*emission,0)
            out[min(order-1,3)] += value
            out[4] += dr.select(learned>0,value,0)
            out[5] += dr.select(learned>=2,value,0)
            for k in range(4):
                out[6+k] += dr.select(mask[k],value,0)
        alive = alive & ~hit_emitter & (si.wi.z>1e-6)
        medium=alive & dr.eq(si.shape,sphere_ptr) if sphere is not None else mi.Bool(False)
        surface=alive & ~medium
        response,kind=bind(si,ray,surface)
        role=dr.select(medium,mi.UInt32(3),kind)
        mask=[mask[0] | (dr.eq(roles,1)&dr.eq(role,2)),
              mask[1] | (dr.eq(roles,2)&dr.eq(role,1)),
              mask[2] | (dr.eq(roles,2)&dr.eq(role,2)),
              mask[3] | (last_medium_from_surface & surface)]
        w,d,power_weight,lp,delta,valid=source.sample(si.p,rng,surface)
        visible,ballistic=visibility(scene,si.p,w,d,valid,sphere,sphere_ptr)
        f,p=response.eval_pdf(si.wi,si.to_local(w),surface & valid)
        val=beta*f*power_weight*dr.select(delta,1.,power(lp,p))
        direct=dr.select(visible,val,0)
        if sphere is not None and order<depth:
            thru=val*ballistic
            out[min(order+1,3)] += thru
            out[4] += thru
            out[5] += dr.select(learned>0,thru,0)
        local,q,wt,ok=response.sample(si.wi,rng.next_float32(),mi.Point2f(rng.next_float32(),rng.next_float32()),surface)
        nxt=si.spawn_ray(si.to_world(local))
        scat=mi.Bool(False)
        if sphere is not None:
            safe=dr.select(medium,si.p,sphere.center+mi.Vector3f(0,0,sphere.radius))
            pos,wo,weight,scat,sample=sphere.sample(safe,ray.d,rng,medium)
            exit_p=sample[0]
            ml,md,iw,_,_,valid=source.sample(exit_p,rng,scat)
            clear,_=visibility(scene,exit_p,ml,md,valid,None,None)
            direct += dr.select(clear,beta*iw*sphere.exit_eval(sample,ml,clear),0)
            nxt.o=dr.select(medium,pos+wo*RAY_EPSILON,nxt.o)
            nxt.d=dr.select(medium,wo,nxt.d)
            wt=dr.select(medium,weight,wt)
            ok=ok | (medium & (dr.max(weight)>0))
        learned=learned+dr.select(surface | scat,mi.UInt32(1),mi.UInt32(0))
        out[min(order,3)] += direct
        out[4] += dr.select(learned>0,direct,0)
        out[5] += dr.select(learned>=2,direct,0)
        for k in range(4):
            out[6+k] += dr.select(mask[k],direct,0)
        if order==depth:
            break
        last=si
        last_medium_from_surface=scat & (roles>0) & (roles<3)
        alive,beta,ray,roles,prev_pdf=alive & ok,dr.select(ok,beta*wt,0),nxt,role,q
        dr.eval(alive,beta,ray,roles,prev_pdf,learned,last_medium_from_surface,rng.state,*mask,*out)
        if not dr.any(alive):
            break
    return out
