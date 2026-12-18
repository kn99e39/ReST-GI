"""Shared adjoint CoFLO composition over position/direction/weight atoms.

Scene geometry owns free-space visibility. Surface actions are radiance kernels
with respect to solid angle. A medium action is a joint boundary-area /
projected-direction response; its ballistic atom uses a discrete measure.
Camera integration consumes disjoint emission, E1, E2 and H states.
"""

import math

import drjit as dr
import mitsuba as mi
import numpy as np


CHANNELS = ("emission", "e1", "e2", "h", "learned", "repeated",
            "diffuse_glossy", "glossy_diffuse", "glossy_glossy", "surface_medium_surface")
EPS = 1e-5


def colors(a):
    return np.stack([np.asarray(a[c]) for c in range(3)], -1)


def power(a, b):
    return dr.sqr(a)/dr.maximum(dr.sqr(a)+dr.sqr(b), 1e-30)


class SphereBoundaryKernel:
    """Compiled nonlocal response of a homogeneous index-matched sphere."""

    def __init__(self, masses, grid, incidence, center, radius, extinction):
        self.e0,self.e1,self.w0,self.w1 = grid
        self.nd = self.w0*self.w1
        self.nbin = self.e0*self.e1*self.nd
        self.ni = masses.shape[0]
        self.min_cos = float(incidence[0])
        self.center = mi.Point3f(*map(float,center))
        self.radius, self.extinction = float(radius), float(extinction)
        joint = masses.reshape(self.ni,self.nbin,3)
        proposal = np.max(joint,axis=-1).astype(np.float64)
        proposal /= np.maximum(proposal.sum(1,keepdims=True),1e-16)
        cdf = np.cumsum(proposal,1)
        cdf[:,-1] = 1.
        marginal = proposal.reshape(self.ni,self.e0*self.e1,self.nd).sum(-1)
        self.mass = mi.Float(np.ascontiguousarray(joint,dtype="f").ravel())
        self.proposal = mi.Float(proposal.astype("f").ravel())
        self.cdf = mi.Float(cdf.astype("f").ravel())
        self.marginal = mi.Float(marginal.astype("f").ravel())

    def chord(self,p,d):
        q = p-self.center
        z = dr.dot(q,d)
        return dr.maximum(-z+dr.sqrt(dr.maximum(z*z+self.radius**2-dr.squared_norm(q),0.)),0.)

    def ballistic(self,p,d):
        chord = self.chord(p,d)
        return chord, dr.exp(-self.extinction*chord)

    def rgb(self, index):
        return mi.Color3f(*(dr.gather(mi.Float,self.mass,index*3+c) for c in range(3)))

    def sample(self,p,incoming,rng,active):
        z = dr.normalize(p-self.center)
        t = incoming-z*dr.dot(incoming,z)
        x = dr.select(dr.squared_norm(t)>1e-10,dr.normalize(t),mi.Frame3f(z).s)
        y = dr.cross(z,x)
        u = dr.clamp((-dr.dot(incoming,z)-self.min_cos)/(1-self.min_cos),0.,1.)*(self.ni-1)
        index = dr.minimum(mi.UInt32(u),self.ni-2)
        row = index+dr.select(rng.next_float32()<u-mi.Float(index),mi.UInt32(1),mi.UInt32(0))
        q = rng.next_float32()
        bin_ = dr.binary_search(0,self.nbin-1,lambda i: dr.gather(mi.Float,self.cdf,row*self.nbin+i)<q)
        patch, wi = bin_//self.nd, bin_%self.nd
        theta = 2*math.pi*((mi.Float(patch%self.e1)+rng.next_float32())/self.e1)-math.pi
        nz = 2*(mi.Float(patch//self.e1)+rng.next_float32())/self.e0-1
        r = dr.sqrt(dr.maximum(1.-nz*nz,0.))
        st,ct = dr.sincos(theta)
        axis = x*ct+y*st
        n = axis*r+z*nz
        tangent,bitangent = axis*nz-z*r,y*ct-x*st
        pos = mi.Point3f(self.center+self.radius*n)
        out_phi = 2*math.pi*((mi.Float(wi%self.w1)+rng.next_float32())/self.w1)-math.pi
        dz = (mi.Float(wi//self.w1)+rng.next_float32())/self.w0
        sp,cp = dr.sincos(out_phi)
        outgoing = n*dz + (tangent*cp+bitangent*sp)*dr.sqrt(dr.maximum(1-dz*dz,0.))
        j = row*self.nbin+bin_
        prob = dr.gather(mi.Float,self.proposal,j)
        marginal = dr.gather(mi.Float,self.marginal,row*(self.e0*self.e1)+patch)
        length, trans = self.ballistic(p,incoming)
        q_ballistic = dr.clamp(trans,.05,.95)
        scatter = active & (rng.next_float32()>=q_ballistic)
        weight = dr.select(scatter, self.rgb(j)/dr.maximum(prob*(1-q_ballistic),1e-20), trans/q_ballistic)
        stop = mi.Point3f(dr.select(scatter,pos,p+incoming*length))
        wo = mi.Vector3f(dr.select(scatter,outgoing,incoming))
        return stop,wo,dr.select(active,weight,0),scatter,(pos,n,tangent,bitangent,row,patch,marginal,q_ballistic)

    def exit_eval(self, sample, d, active):
        p,n,t,b,row,patch,marginal,ballistic = sample
        z = dr.dot(n,d)
        phi = (dr.atan2(dr.dot(d,b),dr.dot(d,t))+math.pi)/(2*math.pi)
        c = dr.minimum(mi.UInt32(dr.clamp(z,0.,1.)*self.w0),self.w0-1)*self.w1
        c += dr.minimum(mi.UInt32(dr.clamp(phi,0.,1.)*self.w1),self.w1-1)
        index = row*self.nbin+patch*self.nd+c
        projected = self.rgb(index)*(self.nd/(2*math.pi))/dr.maximum(marginal*(1-ballistic),1e-20)
        return dr.select(active & (z>0), projected, 0)


def visibility(scene, origin, direction, distance, active, sphere, sphere_ptr):
    shadow = mi.Ray3f(origin+direction*EPS,direction)
    shadow.maxt = dr.maximum(distance-2*EPS,0.)
    if sphere is None:
        return active & ~scene.ray_test(shadow,active), mi.Float(0.)
    hit = scene.ray_intersect(shadow,active)
    crossing = active & hit.is_valid() & dr.eq(hit.shape,sphere_ptr)
    safe_p = dr.select(crossing,hit.p,sphere.center)
    length, factor = sphere.ballistic(safe_p+direction*EPS,direction)
    tail = mi.Ray3f(safe_p+direction*(length+2*EPS),direction)
    tail.maxt = dr.maximum(distance-hit.t-length-4*EPS,0.)
    verified = crossing & (distance>hit.t+length) & ~scene.ray_test(tail,crossing)
    return active & ~hit.is_valid(), dr.select(verified,factor,0)


class MitsubaSources:
    def __init__(self, scene):
        self.scene=scene

    def sample(self,p,rng,active):
        hit=dr.zeros(mi.Interaction3f,dr.width(p))
        hit.p=p
        ds,val=self.scene.sample_emitter_direction(hit,mi.Point2f(rng.next_float32(),rng.next_float32()),False,active)
        return ds.d,ds.dist,val,ds.pdf,ds.delta,active & (ds.pdf>0)


class PointSources:
    def __init__(self, lights):
        self.lights=lights

    def sample(self,p,rng,active):
        lights=self.lights
        idx=mi.UInt32(rng.next_float32()*lights.n)
        w,dist,val,on=mi.Vector3f(0,0,1),mi.Float(0),mi.Color3f(0),mi.Bool(False)
        for j in range(lights.n):
            v=lights.pos[j]-p
            d=dr.maximum(dr.norm(v),EPS)
            wi=v/d
            pick=dr.eq(idx,j)
            w,dist=dr.select(pick,wi,w),dr.select(pick,d,dist)
            val=dr.select(pick,lights.rgb[j]*(lights.n/dr.sqr(d)),val)
            on |= pick & (dr.dot(-wi,lights.axis[j])>lights.cc[j])
        return w,dist,val,mi.Float(1/lights.n),mi.Bool(True),active & on


def compose(scene, bind, source, ray, rng, depth, sphere=None, sphere_ptr=None, finite=False):
    """Apply Sθ and coupling repeatedly. bind yields a material action and family tag."""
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
            nxt.o=dr.select(medium,pos+wo*EPS,nxt.o)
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
