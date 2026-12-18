"""Finite emitter and explicit point-source direction sampling."""

import drjit as dr
import mitsuba as mi

from ..geometry.visibility import RAY_EPSILON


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
            d=dr.maximum(dr.norm(v),RAY_EPSILON)
            wi=v/d
            pick=dr.eq(idx,j)
            w,dist=dr.select(pick,wi,w),dr.select(pick,d,dist)
            val=dr.select(pick,lights.rgb[j]*(lights.n/dr.sqr(d)),val)
            on |= pick & (dr.dot(-wi,lights.axis[j])>lights.cc[j])
        return w,dist,val,mi.Float(1/lights.n),mi.Bool(True),active & on
