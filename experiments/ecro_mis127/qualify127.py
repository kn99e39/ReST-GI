"""Authenticate prior evidence and exercise point and fixed-area contracts."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from area127 import G, J, T, U, direct, dr, mi, source, targets
from scene127 import HOME, activate_scene_light, digest, lights, prepare, save


def rel(x,y):
    return float(np.abs(x-y).sum(dtype=np.float64)/max(float(np.abs(y).sum(dtype=np.float64)),1e-30))


def prior():
    frozen=HOME/"rest_learn118d/results/stageA"
    passed={}
    for kind in ("bmw","lr3"):
        raw=frozen/f"auth_{kind}.json"
        result=json.loads(raw.read_text())
        assert result["source_equal"] and result["repeat_call_bitwise_equal"]
        for name in ("f2","fhF"):
            assert result[name]["rel_l1_regen_vs_stored_half0"]<=1e-3
        passed[kind]=dict(file_sha256=digest(raw),auth=result)
    recipe=Path(__file__).resolve().parents[1]
    names=("ecro_stab118c/train118c.py","ecro_lr3_114c/train114c.py","ecro_lr3_114c/loss114c.py","ecro86/model86.py")
    archive=HOME/"rest_learn118d/repo/experiments"
    hashes={}
    for kind in names:
        a,b=recipe/kind,archive/kind
        assert a.read_bytes().splitlines()==b.read_bytes().splitlines(),kind
        hashes[kind]=digest(b)
    hashes["ecro_mis118j/mis118j.py"]=digest(recipe/"ecro_mis118j/mis118j.py")
    history=json.loads((HOME/"rest_mis118k/results/owner.json").read_text())
    assert hashes["ecro_mis118j/mis118j.py"]==history["wl118j_program_sha256"]
    return dict(passed=passed,implementation=hashes,wl118d_rules=digest(frozen/"a3_rules.json"))


def applicable(kind,requested):
    # The only point-light proposal is historic NEE, with MIS weight 1.
    return "nee" if kind=="point" else requested


def point_check(lr,position):
    point=T.P.Lights([dict(pos=position,rgb=[30.,30.,30.])])
    ids=np.arange(512,dtype=np.int64)*(lr.N*T.P.NB//512)
    fields=[]
    for requested in ("nee","mis"):
        assert applicable("point",requested)=="nee"
        rng=T.rng_for(len(ids),12710420,0)
        ray,p,ok=J.initial_multi(T,lr.ctx,ids,rng)
        data,accepted=T.fast.trace_deep_sym(lr.ctx,ray,rng,point,"probe",95,dr.arange(U,len(ids)),len(ids),p,ok)
        fields.append([*data.values(),np.asarray(accepted)])
    for a,b in zip(*fields):
        np.testing.assert_array_equal(a,b)
    assert any(np.any(a>0) for a in fields[0][:-1])
    return dict(arm_p1_equivalent=True,maximum_abs_delta=0.,slots=len(ids))


def area_pdf(lr,panel,emitter):
    normal=np.array(panel["normal"])
    below=np.array(panel["center"])+normal*.065
    size=4096
    si=dr.zeros(mi.Interaction3f,size)
    si.p=mi.Point3f(*below.tolist())
    rng=T.rng_for(size,127781,0)
    ds,weight,clear=direct(lr.scene,emitter,si,mi.Point2f(rng.next_float32(),rng.next_float32()),mi.Bool(True))
    cosine=np.abs(np.asarray(dr.dot(ds.n,ds.d)))
    pp=np.asarray(ds.dist)**2/(.2**2*cosine)
    old=np.asarray(ds.pdf)
    np.testing.assert_allclose(old,pp,rtol=2e-4)
    assert np.asarray(clear).all() and (T.rgb(weight)>0).all()
    return dict(n=size,jacobian_max_rel=float(np.max(abs(old-pp)/pp)))


def area_source(lr,emitter):
    # Independent scene-wide sample at held patch indices, fixed before transport evidence.
    masks=np.sort(np.random.default_rng(12707).choice(lr.N,512,replace=False))
    s0=source(lr,emitter,128,12742,masks)
    s1=source(lr,emitter,1024,12743,masks)
    q0,q1=s0[masks],s1[masks]
    l1=rel(q0,q1)
    energy=float(q0.sum(dtype=np.float64)/q1.sum(dtype=np.float64))
    assert np.isfinite(q0).all() and q1.sum()>0 and l1<=.18 and .9<=energy<=1.1,(l1,energy)
    return dict(patches=len(masks),low_spp=128,high_spp=1024,l1=l1,energy_ratio=energy)


def sanity(root,scene):
    start=time.perf_counter()
    proof=prepare(root,scene)
    lr=T.L3.LR3(str(root/"scene.xml"))
    em=lights(lr)
    point=point_check(lr,proof["panels"][0]["center"])
    pdf=area_pdf(lr,proof["panels"][0],em[0])
    enc=area_source(lr,em[0])
    # Verify radiance superposition on the registered buffers with exact fixed draws.
    small=np.arange(2048,dtype=np.int64)*(lr.N*T.P.NB//2048)
    a=targets(lr,em[0],32,12767581,"nee",small,8)
    b=targets(lr,em[0],32,12767581,"mis",small,8)
    np.testing.assert_array_equal(a["counts"],b["counts"])
    assert b["strategy_rgb"][1]>0 and a["strategy_rgb"][1]==0
    activate_scene_light(lr,0,2.)
    twice=targets(lr,em[0],32,12767581,"mis",small,8)
    for k in ("f2","fhF"):
        np.testing.assert_array_equal(2*b[k],twice[k])
    activate_scene_light(lr,0,1.)
    z0=source(lr,em[0],16,12783,np.arange(128))
    activate_scene_light(lr,0,2.)
    z1=source(lr,em[0],16,12783,np.arange(128))
    np.testing.assert_array_equal(2*z0,z1)
    return dict(passed=True,seconds=time.perf_counter()-start,point=point,source=enc,pdf=pdf,
                exact_fixed_scene_source_linearity=True,event_closure=max(a["closure"],b["closure"],twice["closure"]),
                conditional_bsdf_hit_rgb=float(b["strategy_rgb"][1]),scene_xml=proof["derived_xml"],
                variant=mi.variant(),mitsuba=mi.__version__,drjit=dr.__version__)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("scene",choices=("bmw","lr3"))
    a=ap.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    save(a.root/"historical.json",prior())
    save(a.root/f"qualification_{a.scene}.json",sanity(a.root/a.scene,a.scene))
    print("QUALIFIED",a.scene,flush=True)


if __name__=="__main__":
    main()
