"""Precision, local basis ablations and diagnostic nonnegative fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from basis118i import angular, joint
from retained118i import H, G, T, corpus, locations


def means(rhs,mass):
    return rhs/np.maximum(mass[...,None],1e-30)


def coefficients(raw):
    m = raw["mass"].reshape(-1,8,4)
    h = raw["rhs"].reshape(-1,8,4,3)
    return dict(C=means(h.sum((1,2))[:,None],m.sum((1,2))[:,None]),
                S=means(h.sum(2),m.sum(2)),
                A=means(h.sum(1),m.sum(1)),
                J=means(raw["rhs"],raw["mass"]))


def positive_fit(raw):
    output = np.zeros_like(raw["rhs"])
    worst = 0.
    for i,(gram,y) in enumerate(zip(raw["gram"],raw["rhs"])):
        # The Cholesky transpose expresses the same weighted least-squares
        # problem without persisting every sample. Use fixed tiny ridge.
        matrix = gram+np.eye(len(gram))*max(np.diag(gram).max()*1e-8,1e-18)
        factor = np.linalg.cholesky(matrix)
        target = np.linalg.solve(factor,y)
        for c in range(3):
            value, _ = nnls(factor.T,target[:,c],maxiter=1024)
            output[i,:,c] = value
            grad = matrix@value-y[:,c]
            bad = np.where(value>0,np.abs(grad),np.maximum(0,-grad))
            worst = max(worst,float(bad.max()/max(np.abs(y[:,c]).max(),1e-30)))
    return output,worst


def predict(table,features,index,throughput):
    return np.einsum("nr,nrc->nc",features,table[index])*throughput


def gather(out, source, target):
    records = [G.pack(out/f"source{source}_r{r}.npz") for r in range(4)]
    for replica,v in enumerate(records):
        if target is not None:
            extra = G.pack(out/f"extend_source{source}_key{target}_r{replica}.npz")
            for k in ("mass","rhs","gram"):
                v[k][target] += extra[k][0]
            v["max_sample_rgb_sum"][target] = max(v["max_sample_rgb_sum"][target],extra["max_sample_rgb_sum"][0])
            v["extended_seed"] = int(extra["seed"])
            v["extended_spp"] = int(extra["spp"])
            v["extended_seconds"] = float(extra["seconds"])
    return records


def features(layout):
    sp = layout["query_spatial"]
    n = len(sp)
    f = {"Qbin":np.full((n,4),.25),"Qexact":angular(layout["query_angles"])}
    return {k:dict(C=np.ones((n,1)),S=sp,A=a,J=joint(sp,a),Jfit=joint(sp,a)) for k,a in f.items()}


def metrics(out,data,layout,targets):
    q = data["q"]
    keys = layout["query_row"]
    assert np.all(keys>=0)
    tp,w = q["throughput"],q["population_weight"]
    frm = features(layout)
    r = dict(metadata_bytes=int(sum(layout[k].nbytes for k in ("anchor","center","scale","width2","parents"))),
             projection_temporary_bytes_per_bank=int(64*(32*32+32*4)*8),
             occupied_rgb_rows=len(layout["parents"])*64*32,
             rgb_bytes=int(layout["reference_rgb_bytes"]),surveyed_parents=len(layout["parents"]),
             surveyed_rows=len(layout["row_parent"]),geometry_seconds=float(layout["geometry_seconds"]),
             angular_clamped=int(layout["query_clamp"].sum()),sources={}, extension_requested={})
    r["persistent_bytes"] = r["rgb_bytes"]+r["metadata_bytes"]
    r["ratio_vs_8x8"] = r["persistent_bytes"]/857310
    masks = dict(principal=(~data["dev"])&(q["region"]==0),other=(~data["dev"])&(q["region"]==1),
                 separated=(~data["dev"])&(q["region"]==0)&data["ids"]["separated"],
                 noncollision=(~data["dev"])&(q["region"]==0)&~data["ids"]["collision"])
    display = {k:q[k] for k in ("pixel","view","region","population_weight")}
    display["row"]=keys
    display["separated"]=data["ids"]["separated"]
    for source in (0,1):
        extension = targets.get(str(source))
        banks = gather(out,source,extension)
        predicted = {}
        solver = []
        for mode,phi in frm.items():
            predicted[mode] = {k:[] for k in phi}
        peak = []
        for b in banks:
            cs = coefficients(b)
            fit,worst = positive_fit(b)
            cs["Jfit"]=fit
            solver.append(worst)
            peak.append(float(b["max_sample_rgb_sum"].max()))
            for mode,ar in frm.items():
                for k,u in ar.items():
                    predicted[mode][k].append(predict(cs[k],u,keys,tp))
        arm_log = [dict(seed=int(b["seed"]),spp=int(b["spp"]),seconds=float(b["seconds"]),
                        **{k:b[k] for k in ("extended_seed","extended_spp","extended_seconds") if k in b}) for b in banks]
        cases = r["sources"][source] = dict(contracts=dict(max_per_bank=peak,fit_kkt=max(solver),
                    fit_converged=max(solver)<=1e-4),sampling=arm_log,stages={},targeted_row=extension)
        for phase,i in (("Qbin",1),("Qexact",0)):
            phys = data["refs"][source,:,i]*tp[None]
            arms = {k:np.stack(v) for k,v in predicted[phase].items()}
            arms["8x8"]=data["previous_native"] if source==0 else data["point"]["projected"]
            if source:
                arms.update({"parent_H":data["point"]["parent"],"4x4x4":data["point"]["volume"]})
            for name,v in arms.items():
                display[f"s{source}_{phase}_{name}"] = v.astype(np.float32)
            display[f"s{source}_{phase}_ref"]=phys.astype(np.float32)
            cases["stages"][phase] = {name:{k:H.score(v[:,take],phys[:,take],w[take]) for k,v in arms.items()}
                                       for name,take in masks.items()}
            m = cases["stages"][phase]["principal"]
            old = min(m["8x8"]["rms"],m["4x4x4"]["rms"]) if source else m["8x8"]["rms"]
            cases.setdefault("relative_improvement",{})[phase]=1-m["J"]["rms"]/old
            residual = {k:m[k]["residual_squared"] for k in ("C","S","A","J")}
            cases.setdefault("interaction",{})[phase] = (
                (residual["S"]+residual["A"]-residual["C"]-residual["J"])/m["C"]["reference_squared"])
        primary = [cases["stages"][q_ty]["principal"]["J"] for q_ty in ("Qbin","Qexact")]
        if extension is None and not all(m["qualified"] for m in primary):
            choose = masks["principal"]
            pred = np.stack(predicted["Qexact"]["J"])[:,choose]
            by_query=pred.var(axis=0,ddof=1).sum(1)*w[choose]
            by_key = np.bincount(keys[choose],weights=by_query,minlength=len(layout["row_parent"]))
            r["extension_requested"][str(source)] = int(by_key.argmax())
    qualified = all(c["stages"][mode]["principal"]["J"]["qualified"]
                    for c in r["sources"].values() for mode in ("Qbin","Qexact"))
    improvement = all(x>=.25 for c in r["sources"].values() for x in c["relative_improvement"].values())
    other = [c["stages"]["Qbin"]["other"] for c in r["sources"].values()]
    nonreg = all(x["J"]["qualified"] and x["J"]["rms"]<=1.1*x["8x8"]["rms"] for x in other)
    r["gate"]=dict(precision=qualified,improvement=improvement,other_nonregression=nonreg,
                    cost=r["ratio_vs_8x8"]<=1.05,stage_c=bool(qualified and improvement and nonreg and r["ratio_vs_8x8"]<=1.05))
    T.save(out/"basis_witnesses.npz",**display)
    return r


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--extended",action="store_true")
    a = cli.parse_args()
    path = a.out/"basis_pilot.json"
    extension = json.loads(path.read_text())["extension_requested"] if a.extended else {}
    r = metrics(a.out,corpus(True),G.pack(a.out/"layout.npz"),extension)
    dst = a.out/("basis_analysis.json" if a.extended or not r["extension_requested"] else "basis_pilot.json")
    dst.write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    print("BASIS gate",r["gate"],"extensions",r["extension_requested"],flush=True)
