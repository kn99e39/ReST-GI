"""Read-only original scene adapters. The transport graph lives in ecro_mch130."""

import json
import math
from pathlib import Path

import numpy as np

from train import ROOT, RAW, P, add, decode_coat, decode_medium


class Scene:
    pass


def load(name):
    with np.load(RAW / f"{name}.npz") as z:
        return dict(z)


def coat(name, omit_residual=False):
    add("fnto_compiled84", "fnto_compiled83")
    import render84 as origin
    import data83
    from conditioned130 import BoundSurfaces, CoatingKernel, DiffuseKernel
    from transport138b import MitsubaSources

    mi,dr=origin.mi,origin.dr
    origin.RR.RES=origin.R81.RES=P["resolution"]
    dr.set_flag(dr.JitFlag.LoopRecord,True)
    dr.set_flag(dr.JitFlag.VCallRecord,True)
    key,light,_=origin.image_spec(name)
    population,index=key.rsplit("_",1)
    original=ROOT/"results/coflo138/wl84_wl101/primary/original_wl83_materials"
    old=ROOT/"results/fnto_compiled81/results/data"
    d=data83.descs(str(original),str(old),population)[int(index)]
    ref_key=f"wl138b_{key}"
    origin.R81.REG[ref_key]=d
    scene=mi.load_dict(origin.R81.scene_dict({"type":"lay81","key":ref_key},light,0))
    coefficients=decode_coat(load("coat"),d)
    coating=CoatingKernel(np.zeros_like(coefficients) if omit_residual else coefficients,d)
    wall=DiffuseKernel([.8]*3,load("surface")["affine"])
    ptr=[mi.ShapePtr(shape) for shape in scene.shapes() if shape.id() in ("sphere","cube")]
    def bind(si,ray,active):
        obj=dr.eq(si.shape,ptr[0]) | dr.eq(si.shape,ptr[1])
        return BoundSurfaces([(obj,coating),(~obj,wall)]),dr.select(obj,mi.UInt32(2),mi.UInt32(1))
    masks=np.load(ROOT/f"results/coflo138/wl84_wl101/primary/wl84_{name}.npz")
    item=Scene()
    item.scene,item.bind,item.source=scene,bind,MitsubaSources(scene)
    item.rays=lambda seed,b: origin.rays_gpu(seed,b)
    item.reference=lambda spp,seed: origin.render_g(scene,spp,seed,8,max_depth=4)[0]
    item.masks={k:masks[k] for k in ("object","highlight")}
    item.identity=dict(descriptor=d.tolist(),light=light,pose=0,case=name)
    return item


def tour(case,state,omit_scatter=False,medium_oracle=False):
    add("ecro_dyn101","ecro_material100","ecro86")
    import pt100
    import seq101
    import common100
    from conditioned130 import VisibilityKernel
    from transport138b import PointSources,SphereBoundaryKernel

    pt,mi,dr=pt100.PT,pt100.mi,pt100.dr
    dr.set_flag(dr.JitFlag.LoopRecord,True)
    workload={"near":"V_NEAR_TOUR","sss":"V_SSS_TOUR"}[case]
    _,all_states=seq101.tour_states(workload)
    geom,lights,_,_=next(row for row in all_states if row[2]==state)
    camera=dict(common100.P["datasets"][case]["camera"],res=P["resolution"])
    context=pt100.Ctx(geom,case)
    models=load("surface")
    visible=VisibilityKernel(models["correlated"])
    compiled=context.mats.states.copy()
    diff=compiled[:,[0,8,16]]
    compiled[:,[0,8,16]]=np.maximum(np.column_stack((np.ones(len(diff)),diff))@models["affine"],0.)

    class ERAction(pt.CD.DrClosure83):
        # Existing refracted/cosine/VNDF basis, learned joint directional masking.
        def _lobe(self,k,wi,wo,want_eval,want_pdf):
            hs=wi+wo
            h=hs/dr.maximum(dr.norm(hs),1e-6)
            ci,co=dr.maximum(wi.z,0.),dr.maximum(wo.z,0.)
            den=h.x*h.x*self.iau2[k]+h.y*h.y*self.iav2[k]+h.z*h.z
            ds=self.dn[k]*dr.rcp(den*den)
            si=dr.sqrt(ci*ci+self.au2[k]*wi.x*wi.x+self.av2[k]*wi.y*wi.y)
            g,p=None,None
            if want_eval:
                so=dr.sqrt(co*co+self.au2[k]*wo.x*wo.x+self.av2[k]*wo.y*wo.y)
                attenuation=visible(ci/dr.maximum(si,1e-10),co/dr.maximum(so,1e-10))
                m=1.-dr.clamp(dr.dot(wi,h),0.,1.)
                fresnel=self.f0[k]+(1.-self.f0[k])*dr.sqr(dr.sqr(m))*m
                g=fresnel*ds*attenuation/dr.maximum(4*ci*co,1e-25)
            if want_pdf:
                p=ds/dr.maximum(2*(ci+si),1e-25)
            return g,p

    glossy=mi.UInt32(np.any(compiled[:,:24].reshape(-1,3,8)[:,:,1:] > 0,axis=(1,2)).astype(np.uint32)+1)
    def bind(si,ray,active):
        shape=context.shape_id(si)
        patch,_=context.patch_bin(si,shape,-ray.d)
        mat=dr.gather(mi.UInt32,context.PMATU,patch,active)
        return ERAction("ER",compiled,mat),dr.gather(mi.UInt32,glossy,mat,active)
    light=pt.Lights(lights)
    def physical(spp,seed):
        z,_=context.render(light,"ER",camera,P["resolution"],spp,seed,"cam",b=8)
        pack=pt.pack(z,P["resolution"],spp)
        return np.stack((np.zeros_like(pack["e1"]),pack["e1"],pack["e2"],pack["h"]),axis=-2)
    item=Scene()
    item.scene,item.source,item.bind=context.scene,PointSources(light),bind
    item.rays=lambda seed,b: pt.gen_rays(camera,P["resolution"],b,mi.PCG32(size=P["resolution"]**2*b,initstate=dr.opaque(mi.UInt64,seed)))
    item.reference=physical
    item.masks={"stationary":np.load(ROOT/f"results/coflo138/wl84_wl101/primary/wl101_{case}.npz")["stationary"]}
    item.identity=dict(workload=workload,state=state,camera=camera,geometry=geom,lights=lights)
    if case=="sss":
        shape=pt.S.FX["sphere"]
        radius=shape["radius"]
        albedo=[float(context.albedo[c][0]) for c in range(3)]
        model=load("medium")
        mass=load("medium_oracle")["mass"] if medium_oracle else decode_medium(model,radius*context.sigma,albedo)
        item.sphere=SphereBoundaryKernel(np.zeros_like(mass) if omit_scatter else mass,(*P["medium"]["exit_grid"],*P["medium"]["direction_grid"]),
                                         model["incidence"],shape["center"],radius,context.sigma)
        item.sphere_ptr=mi.ShapePtr(next(s for s in context.scene.shapes() if s.id()=="sph"))
        item.identity["medium"]=dict(radius=radius,center=shape["center"],extinction=context.sigma,albedo=albedo)
    return item


def area(name):
    add("ecro_use138")
    from opaque_views import MI as mi, C, SC, TD, W, rgb
    from conditioned130 import BoundSurfaces,ConductorKernel,DiffuseKernel,VisibilityKernel
    from transport138b import MitsubaSources

    # Existing quick_edit_4096/render.py supplies the saved fixture and edit values.
    origin=np.asarray(C.FIX_LIGHT["pos"])
    position=origin+[-.65,0.,.28] if name=="light_moved" else origin
    sphere=C.FIX_SPHERE_C_MOVED if name=="sphere_moved" else C.FIX_SPHERE_C
    cfg={"lights":[C.FIX_LIGHT],"object":{"shape":"sphere","kind":"opaque","c":sphere}}
    res=P["resolution"]
    d=TD.scene_dict(cfg,"V0",res,1,0,None)
    texture=dict(type="bitmap",bitmap=mi.Bitmap(SC.texture("cchk").astype(np.float32)),
                 filter_type="nearest",wrap_mode="clamp",raw=True)
    d["back"]["bsdf"]["reflectance"]=texture
    d["floor"]["bsdf"]=dict(type="roughconductor",material="none",distribution="ggx",
                            alpha=.025,specular_reflectance=rgb([.82]*3))
    normal=np.array([0.,-math.cos(math.pi/6),math.sin(math.pi/6)])
    world=mi.ScalarTransform4f.look_at(origin=position,target=position+normal,up=[0.,0.,1.])
    half=(.38,.24)
    phi=4*math.pi**2*C.R_LIGHT**2*np.asarray(C.FIX_LIGHT["L"])
    radiance=phi/(math.pi*4*math.prod(half))
    d["light0"]=dict(type="rectangle",to_world=world@mi.ScalarTransform4f.scale([*half,1.]),
                     emitter=dict(type="area",radiance=rgb(radiance)),bsdf=dict(type="diffuse",reflectance=0.))
    scene=mi.load_dict(d)
    ctx=TD.Ctx(cfg,"V0",res)
    ctx.scene,ctx.sensor,ctx.has_obj=scene,scene.sensors()[0],False
    model=load("surface")
    glossy=ConductorKernel(.025,[.82]*3,VisibilityKernel(model["separable"]))
    descriptors={name_:C.ALBEDO[material] for (name_,_,_,_,_,_,_,_,material) in C.rects()}
    descriptors["object"]=C.ALBEDO[4]
    descriptors["light0"]=[0.]*3
    tex=mi.load_dict(texture)
    shapes=[(mi.ShapePtr(shape),shape.id()) for shape in scene.shapes()]
    diffuse={k:DiffuseKernel(v,model["affine"]) for k,v in descriptors.items()}
    dr=W.dr
    def bind(si,ray,active):
        floor=mi.Bool(False)
        layers=[]
        for ptr,key in shapes:
            mask=dr.eq(si.shape,ptr)
            if key=="floor":
                layers.append((mask,glossy))
                floor=mask
            else:
                layers.append((mask,DiffuseKernel(tex.eval_3(si),model["affine"]) if key=="back" else diffuse[key]))
        return BoundSurfaces(layers),dr.select(floor,mi.UInt32(2),mi.UInt32(1))
    def rays(seed,b):
        n=res*res
        idx=dr.arange(mi.UInt32,n*b)
        pixel=idx//b
        rng=TD.Rng(seed,n*b)
        uv=mi.Point2f(mi.Float(pixel%res)+rng.next_1d(),mi.Float(pixel//res)+rng.next_1d())/res
        ray,_=ctx.sensor.sample_ray(0.,.5,uv,mi.Point2f(.5))
        return ray,pixel
    def physical(spp,seed):
        return W.qd_camera(ctx,spp,seed,chunk=8,depth=P["fixtures"]["area"]["depth"])[...,W.QB.index("total"),:]
    floor_crop=np.zeros((res,res),bool)
    floor_crop[int(.69*res):int(.92*res),int(.20*res):int(.8*res)]=True
    item=Scene()
    item.scene,item.bind,item.source=scene,bind,MitsubaSources(scene)
    item.rays,item.reference,item.masks=rays,physical,{"floor_crop":floor_crop}
    item.identity=dict(name=name,sphere=list(sphere),light=position.tolist(),normal=normal.tolist(),
                       radiance=radiance.tolist(),half_extents=half,camera="V0")
    item.finite=True
    return item
