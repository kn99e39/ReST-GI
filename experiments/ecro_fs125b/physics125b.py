"""Independent physical source projection and planar ER identical-bin witness."""
import argparse
from pathlib import Path

import numpy as np
import torch

from source125b import Source,DEV,SHAPE,configure,features,encode,native_scalar,quadrature_xyz,json_write,npz_write,F,U,dr,mi,PT
from data125a import load_glossy
from fit125a import rel_l1


def planar(mats,light_z,light_phi,seed,n):
    """Unit incident irradiance, independent uniform-solid-angle outgoing bins."""
    rng=np.random.default_rng(seed)
    az=(np.arange(64)%16+rng.random((n,64),dtype=np.float32))*(2*np.pi/16)-np.pi
    z=(np.arange(64)//16+rng.random((n,64),dtype=np.float32))/4
    w=np.sqrt(1-z*z)
    cast=lambda x:F(np.tile(x.flatten().astype(np.float32),len(mats)))
    o=mi.Vector3f(cast(w*np.cos(az)),cast(w*np.sin(az)),cast(z))
    c=PT.CD.DrClosure83("ER",mats,U(np.repeat(np.arange(len(mats),dtype=np.uint32),n*64)))
    t=np.sqrt(1-light_z*light_z)
    d=mi.Vector3f(float(t*np.cos(light_phi)),float(t*np.sin(light_phi)),float(light_z))
    v=c.eval(o,d)/light_z
    dr.eval(v)
    dr.sync_thread()
    return np.column_stack([np.asarray(v[i]) for i in range(3)]).reshape(len(mats),n,64,3).mean(1)


def atom(x,slot=35):
    x=torch.as_tensor(x,dtype=torch.float32,device=DEV).reshape(-1,4)
    f=torch.ones(len(x),3,device=DEV)
    return Source(torch.full((len(x),),slot,device=DEV,dtype=torch.long),x,f,torch.ones(len(x),device=DEV,dtype=torch.bool))


def witness(root,n=2048):
    mats=load_glossy(1).mat_states.cpu().numpy()
    # Each point is
    # an actual directional atom with unit irradiance, not a smooth bin field.
    p=lambda u:(3+u)*2*np.pi/16-np.pi
    z=lambda u:(2+u)/4
    anchors=np.stack([planar(mats,z(a),p(b),125909+3*i,n)
                      for i,(a,b) in enumerate(np.ndindex(3,3)) for a,b in [(a*.5,b*.5)]])
    beta=torch.stack([encode(atom([.5,.5,.5,u]),1)[0,35] for u in (.1,.9)])
    assert torch.equal(native_scalar(atom([.5,.5,.5,.1]),1),native_scalar(atom([.5,.5,.5,.9]),1))
    ref=np.stack([np.stack([planar(mats,z(.5),p(u),125219+811*i+97*j,n)
                  for i,u in enumerate((.1,.9))]) for j in (0,1)])
    weight=beta.reshape(2,*SHAPE,3).sum((1,2)).reshape(2,9,3)
    pred=torch.einsum("qkc,kmoc->qmoc",weight,torch.as_tensor(anchors,device=DEV))
    q0,q1=(torch.as_tensor(t,device=DEV) for t in ref)
    y=(q0+q1)*.5
    midpoint=pred.mean(0)
    scores={}
    for j in range(len(mats)):
        d=pred[1,j]-pred[0,j]
        truth=y[1,j]-y[0,j]
        scores[str(j)]=dict(native_changes=False,source_beta_difference=rel_l1(beta[0],beta[1]),
            target_separation=rel_l1(y[0,j],y[1,j]),reference_split=rel_l1(q0[:,j],q1[:,j]),
            functional_action_error=rel_l1(pred[:,j],y[:,j]),
            identical_scalar_oracle_error=rel_l1(midpoint[j].expand_as(y[:,j]),y[:,j]),
            change_dot=float((d*truth).sum()),change_error=rel_l1(d,truth))
    npz_write(root/"plots"/"witness.npz",reference=ref,pred=pred.cpu().numpy(),beta=beta.cpu().numpy())
    return scores


def incident(case,q):
    x,y,z,p=q.unbind(-1)
    ones=torch.ones_like(x)
    if case=="smooth":
        return ones*(.2+.5*x+.25*y),ones.bool()
    if case=="edge":
        vis=x>.29+.31*y
    elif case=="disk":
        vis=(x-.44).square()+(y-.51).square()>.27**2
    elif case=="two_lights":
        k=(x>.3).float()+.7*(y<.58).float()
        return k,k>0
    elif case=="narrow":
        k=(((z-.61).square()+(p-.32).square())<.09**2).float()
        return k,k>0
    else:
        vis=(p-.18-.66*x).abs()<.115
    return vis.float(),vis


def transfer(pos):
    """Physical cosine/inverse-square coupling from unit Lambertian planar probes."""
    x,y,z,p=pos.unbind(-1)
    def f(cx,cy):
        r2=(x-cx).square()+(y-cy).square()+.22**2
        return .22**2/r2.square()/torch.pi
    # The slab example correlates a finite angular stop with a free-flight receiver.
    return torch.stack((f(.16,.52)*(.15+z*.85),f(.82,.54)*(.15+p*.85),f(.47,.2)),1)


def draws(n,seed):
    return torch.quasirandom.SobolEngine(4,scramble=True,seed=seed).draw(n).to(DEV)


def cases(root):
    pt=quadrature_xyz()
    kernel=transfer(pt)
    q=draws(32768,125781)
    q2=draws(65536,125882)
    q3=draws(65536,125985)
    map_xy=torch.cartesian_prod(*([torch.linspace(0,1,128,device=DEV)]*2))
    source_maps={}
    rows={}
    for name in ("smooth","edge","disk","two_lights","narrow","correlated"):
        amp,mask=incident(name,q)
        hi,vis=incident(name,q2)
        hi2,_=incident(name,q3)
        s=atom(q)
        s.power*=amp[:,None]/len(q)
        scalar=(s.power[:,0].sum()*transfer(q3).mean(0))
        label=(hi[:,None]*transfer(q2)).mean(0)
        second=(hi2[:,None]*transfer(q3)).mean(0)
        result={"reference_split":rel_l1(second,label),"native_energy":float(s.power[:,0].sum()),
                "reference_energy":float(hi.mean()),"scalar_action_l1":rel_l1(scalar,label),
                "native_atom_action_l1":rel_l1((amp[:,None]*transfer(q)).mean(0),label),
                "energy_error":float((s.power[:,0].sum()-hi.mean()).abs()/hi.mean())}
        for mode in ("space","angle","joint"):
            beta=encode(s,1,mode)[0,35,:,0]
            value=beta@kernel
            result[mode+"_action_l1"]=rel_l1(value,label)
        # Observe spatial visibility directly before averaging for the 2-D maps.
        chunk=torch.cat((map_xy,torch.full_like(map_xy,.5)),1)
        im,reg=incident(name,chunk)
        source_maps[name]=im.reshape(128,128).cpu().numpy()
        if name in ("edge","disk"):
            kept=q[s.power[:,0]>0,:2]
            # Retain measured positive atoms and geometry-defined visibility
            # separately. This tests loss in the projected coefficient state.
            beta=encode(s,1)[0,35,:,0].reshape(SHAPE).sum((2,3))
            error=1-((kept[:,0]>.29+.31*kept[:,1]) if name=="edge" else
                     ((kept[:,0]-.44).square()+(kept[:,1]-.51).square()>.27**2)).float().mean()
            result.update(exact_atom_shadow_leakage=float(error),visible_native_atoms=len(kept))
            mu=beta.flatten()
            # Interpret the positive moments as coefficients of tent *densities*
            # only to quantify representational leakage. The sender never uses
            # this inverse surrogate and consumes beta directly.
            sxy,weight=features(chunk,"space")
            p=mu[(sxy//9)]*weight
            approx=p.sum(-1)
            approx=approx.reshape(128,128)
            source_maps[name+"_projected"]=approx.cpu().numpy()
            result["tent_density_shadow_leakage"]=float(approx[~reg.reshape(128,128)].sum()/approx.sum())
        if name in ("edge","disk"):
            full=encode(atom(q),1)[0,35,:,0].reshape(SHAPE).sum((2,3))
            occupancy=(beta/(full/len(q)).clamp_min(1e-8)).flatten()
            projection=(occupancy[sxy//9]*weight).sum(-1).reshape(128,128)>=.5
            boundary=torch.zeros_like(projection)
            boundary[:-1]|=projection[:-1]!=projection[1:]
            boundary[:,:-1]|=projection[:,:-1]!=projection[:,1:]
            x,y=map_xy.unbind(1)
            distance=(x-.29-.31*y).abs()/(1+.31**2)**.5 if name=="edge" else (
                (x-.44).square()+(y-.51).square()).sqrt().sub(.27).abs()
            z=distance.reshape(128,128)[boundary]
            result.update(boundary_mean_distance=float(z.mean()) if len(z) else None,
                          boundary_p95_distance=float(z.quantile(.95)) if len(z) else None,
                          visibility_pixel_error=float((projection!=reg.reshape(128,128)).float().mean()))
        if name=="narrow":
            angular=encode(s,1)[0,35,:,0].reshape(SHAPE).sum((0,1))
            nodes=torch.cartesian_prod(torch.linspace(0,1,3,device=DEV),torch.linspace(0,1,3,device=DEV))
            centroid=(angular.flatten()[:,None]*nodes).sum(0)/angular.sum()
            result.update(angle_centroid=centroid.cpu().tolist(),
                          angle_centroid_ref=((hi[:,None]*q2[:,2:]).sum(0)/hi.sum()).cpu().tolist(),
                          peak_test_location=nodes[angular.argmax()].cpu().tolist(),
                          peak_test_mass_fraction=float(angular.max()/angular.sum()))
        rows[name]=result
    npz_write(root/"plots"/"physical_source.npz",**source_maps)
    return rows


def contracts():
    configure()
    q=draws(128,125003)
    one,two=atom(q,35),atom(1-q,36)
    before=encode(one,1)
    after=encode(two,1)
    cat=Source(*(torch.cat((a,b)) for a,b in zip(vars(one).values(),vars(two).values())))
    base=encode(cat,1)
    residual=rel_l1(base,before+after)
    scalar=rel_l1(base.sum(2),native_scalar(cat,1))
    for x in (one,two,cat):
        x.power*=2.
    scale=rel_l1(encode(cat,1),base*2)
    cat.power.zero_()
    zero=float(encode(cat,1).abs().max())
    full=atom(draws(64,125005))
    full.slot=torch.arange(64,device=DEV)
    all_bins=encode(full,1).sum(2)
    assert torch.allclose(all_bins,torch.ones_like(all_bins),atol=1e-6,rtol=0)
    assert residual<5e-6 and scalar<5e-6 and scale<5e-6 and zero==0. and float(base.min())>=0
    uniform=draws(8192,125007)
    beta=encode(atom(uniform),1)[0,35,:,0]
    assert abs(float(beta.sum())-len(uniform))<.01
    return dict(original_bins=64,original_rays_per_bin=8,projected_error=scalar,additive=residual,
                intensity_scale=scale,zero=zero,all_direction_addresses=True,constant_field_energy=float(beta.sum()))


def run(root):
    configure()
    result={"contracts":contracts(),"equal_bin":witness(root),"source_cases":cases(root)}
    json_write(root/"physical.json",result)
    print("Completed source physical qualification",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
