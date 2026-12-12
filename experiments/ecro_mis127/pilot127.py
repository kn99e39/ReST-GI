"""Independent area-estimator agreement, sampling reliability and OWN scale analysis."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from area127 import J, T, targets
from qualify127 import rel
from scene127 import activate_scene_light, lights, save

COMPONENTS=("whole","single","global")


PHYS_SLOTS, PHYS_SPP, PHYS_REPLICAS = 2048, 1024, 8
REPLICA_SPP, REF_SPP, PANELS = 64, 512, (0, 5)
SEED_OFFSET = 0          # development runs only (test127); evidence uses 0


def legacy(lr, slots, spp, seed):
    """WL118J native scene-mixture Balance MIS (all emitters sampled by the scene pmf; only the active panel emits)."""
    accepted=np.zeros(len(slots),np.int64)
    accum=np.zeros((2,len(slots),3))
    batch=min(128,spp)
    for i in range(spp//batch):
        f2,fh,ok,_=J.launch(T,lr,slots,batch,seed,i,"bal")
        accepted+=ok.reshape(batch,len(slots)).sum(0)
        for k,data in enumerate((f2,fh)):
            accum[k]+=data.reshape(batch,len(slots),3).sum(0)
    return dict(f2=accum[0]/np.maximum(accepted[:,None],1),fhF=accum[1]/np.maximum(accepted[:,None],1),counts=accepted,
                strategy_rgb=np.full(2,np.nan))


def pieces(record):
    a,b=record["f2"],record["fhF"]
    return a+b,a,b


def physical(lr, which):
    """Expectation agreement of four independent estimators of the same conditional integral on a fixed random slot set.

    PHYS_REPLICAS independent replicas per estimator (seeds disjoint across estimators and scenes); the statistic per replica
    is the slot-and-channel mean of whole / single / global. Agreement with Balance MIS: |difference| <= 5 SE + 3 % of the
    MIS mean, per component. MIS must be precise (relative SE of whole <= 0.12). The BSDF-only estimator enters the decision
    only where its own precision allows (relative SE of whole <= 0.12); otherwise it is reported as unresolved."""
    slots=np.sort(np.random.default_rng(127706+(which=="lr3")).choice(lr.N*T.P.NB,PHYS_SLOTS,replace=False))
    activate_scene_light(lr,0)
    emitter=lights(lr)[0]
    outcomes,accounting={},{}
    for i,mode in enumerate(("native_mixture","nee","mis","bsdf")):
        moments,rows=[],[]
        for rep in range(PHYS_REPLICAS):
            seed=SEED_OFFSET+1277100000+100*i+rep+(which=="lr3")*10000
            values=legacy(lr,slots,PHYS_SPP,seed) if i==0 else targets(lr,emitter,PHYS_SPP,seed,mode,slots,128)
            moments.append([float(a.mean(dtype=np.float64)) for a in pieces(values)])
            rows.append(dict(seed=seed,accepted=int(values["counts"].sum()),proposals=PHYS_SPP*len(slots),
                             strategy_rgb_nee_hit=[None if not np.isfinite(x) else float(x) for x in values["strategy_rgb"]]))
        outcomes[mode]=np.asarray(moments)
        accounting[mode]=rows
    n=PHYS_REPLICAS
    se=lambda v: v.std(0,ddof=1)/np.sqrt(n)
    summaries={m:dict(values=v.tolist(),mean=v.mean(0).tolist(),se=se(v).tolist(),
                      relative_se=(se(v)/np.maximum(np.abs(v.mean(0)),1e-30)).tolist()) for m,v in outcomes.items()}
    ref=outcomes["mis"]
    comparisons={}
    for k,v in outcomes.items():
        if k=="mis":
            continue
        u=np.sqrt(se(v)**2+se(ref)**2)
        difference=np.abs(v.mean(0)-ref.mean(0))
        allowed=5*u+.03*ref.mean(0)
        resolved=k!="bsdf" or summaries[k]["relative_se"][0]<=.12
        comparisons[k]=dict(absolute_diff=difference.tolist(),allowed=allowed.tolist(),consistent=bool(np.all(difference<=allowed)),
                            resolved=bool(resolved),z=(difference/np.maximum(u,1e-30)).tolist())
    precision=se(ref)/np.maximum(ref.mean(0),1e-30)
    pass_=all(v["consistent"] for v in comparisons.values() if v["resolved"]) and precision[0]<=.12 and ref.mean()>0
    return dict(passed=bool(pass_),slots=len(slots),proposals_per_replica=PHYS_SPP,replicas=n,components=COMPONENTS,
                estimates=summaries,comparison=comparisons,mis_relative_se=precision.tolist(),accounting=accounting)


def gamma(predictor, target):
    p2,ph=(np.asarray(x,np.float64) for x in predictor)
    t2,th=(np.asarray(x,np.float64) for x in target)
    total=(t2+th).reshape(-1,T.P.NB,3)
    den=total.mean(1,keepdims=True)+.5*total.mean()
    assert den.min()>0
    w=(1/np.square(den)).repeat(T.P.NB,axis=1).reshape(-1,3)
    independent=(p2+ph).reshape(-1,T.P.NB,3)
    alt=(1/np.square(independent.mean(1,keepdims=True)+.5*independent.mean())).repeat(T.P.NB,axis=1).reshape(-1,3)
    def loss(weight):
        rows=[]
        for p,t in ((p2+ph,t2+th),(p2,t2),(ph,th)):
            a,b,c=(np.sum(weight*v,dtype=np.float64) for v in (p*p,p*t,t*t))
            rows.append([a,b,c])
        sums=np.array(rows).sum(0)
        return dict(common_gamma=float(sums[1]/max(sums[0],1e-30)),
                    component_gamma=[float(r[1]/max(r[0],1e-30)) for r in rows],
                    unit_vs_zero=float((sums[0]-2*sums[1]+sums[2])/max(sums[2],1e-30)),
                    energy_share=np.array(rows)[:,2].tolist())
    return dict(own=loss(w),independent_denominator=loss(alt))


def metrics(rows, held):
    data=np.stack([np.stack(pieces(x)) for x in rows]).astype(np.float64)
    p=np.stack(pieces(held)).astype(np.float64)
    stats={}
    def top_share(values, fraction):
        n=max(1,int(len(values)*fraction))
        return float(np.partition(values,-n)[-n:].sum()/max(values.sum(),1e-30))
    for i,kind in enumerate(COMPONENTS):
        d,a=data[:,i],p[i]
        patches=lambda x: x.sum(1).reshape(-1,T.P.NB).sum(1)
        stats[kind]=dict(replica_rel_l1=float(np.mean([rel(d[j],d[k]) for j,k in ((0,1),(2,3))])),
                         replica_squared_variance_norm=float(d.var(0,ddof=1).sum()/max(np.square(a).sum(),1e-30)),
                         rel_l1_to_independent=[rel(rep,a) for rep in d],
                         energy_over_independent=[float(rep.sum()/max(a.sum(),1e-30)) for rep in d],
                         zero_slot_fraction=float((d.sum(2)==0).mean()),
                         reference_zero_slot_fraction=float((a.sum(1)==0).mean()),
                         replica_top_0p1pct_slot_share=[top_share(rep.sum(1),.001) for rep in d],
                         reference_top_0p1pct_slot_share=top_share(a.sum(1),.001),
                         replica_top_1pct_patch_share=[top_share(patches(rep),.01) for rep in d],
                         reference_top_1pct_patch_share=top_share(patches(a),.01))
    extremes=[float(r["maximum"].max()/max(np.sum((r["f2"]+r["fhF"])*r["counts"][:,None]),1e-30)) for r in rows]
    accounting=[dict(accepted=int(r["counts"].sum()),strategy_rgb_nee_hit=np.asarray(r["strategy_rgb"],np.float64).tolist(),
                     closure=float(r["closure"]),seconds=float(r["seconds"])) for r in rows]
    return dict(components=stats,max_sample_share=extremes,accounting=accounting,
                losses=[gamma((held["f2"],held["fhF"]),(r["f2"],r["fhF"])) for r in rows])


def bank(path,lr,emitter,spp,seed,arm):
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            record=dict(f)
        assert int(record["seed"])==seed and int(record["spp"])==spp and str(record["arm"])==arm
        return record
    tick=time.perf_counter()
    fields=targets(lr,emitter,spp,seed,arm)
    fields.update(seconds=time.perf_counter()-tick,seed=seed,spp=spp,arm=arm)
    T.save(path,**fields)
    print("BANK",path,round(fields["seconds"],2),flush=True)
    return fields


def pool(a,b):
    ca,cb=a["counts"][:,None],b["counts"][:,None]
    return {k:((a[k]*ca+b[k]*cb)/np.maximum(ca+cb,1)).astype(np.float32) for k in ("f2","fhF")}


def pilot(root,kind):
    folder=root/kind
    if (folder/"pilot.json").exists():
        return json.loads((folder/"pilot.json").read_text())
    lr=T.L3.LR3(str(folder/"scene.xml"))
    check_path=folder/"physical_integral.json"
    if check_path.exists():
        check=json.loads(check_path.read_text())
    else:
        check=physical(lr,kind)
        save(check_path,check)
    if not check["passed"]:
        result=dict(passed=False,stage="independent physical transport agreement",integral=check)
        save(folder/"pilot.json",result)
        return result
    # The compatibility check dims nonselected emitters. Reload the exact
    # fixture so each conditional target finds its authored unit radiance.
    lr=T.L3.LR3(str(folder/"scene.xml"))
    checked=lights(lr)
    results={}
    for panel in PANELS:
        dst=folder/f"pilot_panel{panel:02d}"
        dst.mkdir(exist_ok=True)
        seed=SEED_OFFSET+1278000000+(kind=="lr3")*100000+panel*1000
        n,m=([bank(dst/f"{arm}_{r}.npz",lr,checked[panel],REPLICA_SPP,seed+r,arm) for r in range(4)] for arm in ("nee","mis"))
        for a,b in zip(n,m):
            np.testing.assert_array_equal(a["counts"],b["counts"])
        half=[bank(dst/f"reference_{r}.npz",lr,checked[panel],REF_SPP,seed+100+r,"mis") for r in range(2)]
        combined=pool(*half)
        p,q=(np.stack(pieces(z)) for z in half)
        split={k:rel(a,b) for k,a,b in zip(COMPONENTS,p,q)}
        results[panel]=dict(split_rel_l1=split,nee=metrics(n,combined),mis=metrics(m,combined),
                            timings={k:[float(x["seconds"]) for x in ls] for k,ls in (("nee",n),("mis",m),("reference",half))})
    decision=all(row["split_rel_l1"]["whole"]<=.35 for row in results.values())
    result=dict(passed=bool(decision),stage="target precision",panels=results,integral=check)
    save(folder/"pilot.json",result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("scene",choices=("bmw","lr3"))
    a=cli.parse_args()
    print("PILOT",a.scene,pilot(a.root,a.scene)["passed"],flush=True)
