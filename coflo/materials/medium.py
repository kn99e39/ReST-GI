"""Joint first-exit response and ballistic continuation for a homogeneous sphere."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np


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
