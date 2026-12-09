"""Run the frozen reference ladder and crossed table/readout experiment."""

import argparse
import fcntl
from pathlib import Path
import time

import numpy as np

from camera118k import HOME, HIGH, NativeDomain, T, sums, trace
from qualify118k import CAMERAS, OWNER, digest, load, save_json

PROTOCOL = load(Path(__file__).with_name("protocol.json"))
RES = tuple(PROTOCOL["camera"]["resolution"])
PILOTS = PROTOCOL["references"]["spp_ladder_per_replica"]
N = RES[0]*RES[1]
SHAPE = (RES[1], RES[0], 3)
SCALES = (1, 4, 16)
KEYS = ("e0","e1","e2",*HIGH,"direct_nee","direct_bsdf")


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def rgb_mean(fields):
    return np.mean(fields,0,dtype=np.float64)


def table_samples(lr, out):
    import sys
    sys.path.insert(0, str(HOME/"rest_mis118j"))
    import mis118j as J

    slots = np.arange(lr.N*T.P.NB,dtype=np.int64)
    shape = (lr.N, T.P.NB, 3)
    with (out/"table_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for replica in range(4):
            build_table(J,lr,out,slots,shape,replica)


def build_table(J, lr, out, slots, shape, replica):
    dst = out/f"table_{replica}.npz"
    seed = 1963000000+replica
    if dst.exists():
        with np.load(dst) as d:
            assert int(d["seed"])==seed and int(d["spp"])==512 and d["native"].shape==shape
        return
    start = time.perf_counter()
    first = np.zeros((len(slots),3),np.float64)
    later = np.zeros_like(first)
    counts = np.zeros(len(slots),np.int64)
    for launch in range(128):
        f,g,ok,_ = J.launch(T,lr,slots,4,seed,launch,"bal")
        assert np.isfinite(f).all() and np.isfinite(g).all() and (f>=0).all() and (g>=0).all()
        assert not np.any((f+g)[~ok])
        first += f.reshape(4,-1,3).sum(0)
        later += g.reshape(4,-1,3).sum(0)
        counts += ok.reshape(4,-1).sum(0)
        if (launch+1)%32==0:
            print(f"OPAQUE TABLE {replica} {4*(launch+1)}/512",flush=True)
    den = np.maximum(counts[:,None],1)
    f2 = (first/den).reshape(shape).astype(np.float32)
    fhF = (later/den).reshape(shape).astype(np.float32)
    T.save(dst,native=f2+fhF,f2=f2,fhF=fhF,counts=counts.reshape(shape[:2]),seed=seed,spp=512,
           seconds=time.perf_counter()-start)


def reference(lr, cam, seed, spp, path):
    if path.exists():
        old = load_npz(path)
        assert int(old["seed"])==seed and int(old["spp"])==spp
        return old
    start = time.perf_counter()
    sensor = T.L3.sensor(cam,RES)
    domain = NativeDomain(lr.ctx)
    acc = {k: np.zeros(SHAPE,np.float64) for k in KEYS}
    peak = 0.
    batch = PROTOCOL["camera"]["launch_spp"]
    for seq,done in enumerate(range(0,spp,batch)):
        b = min(batch,spp-done)
        rng = T.rng_for(N*b,seed,seq)
        ray,pix = lr.gen_rays(sensor,RES,b,rng)
        fields = trace(domain,ray,rng)
        batches = sums(fields,pix,RES)
        for k,v in batches.items():
            acc[k] += v
        peak = max(peak,float(sum(batches[k] for k in HIGH).max()))
    for value in acc.values():
        assert np.isfinite(value).all() and (value>=0).all()
    data = {k:(v/spp).astype(np.float32) for k,v in acc.items()}
    scatter = sum(acc[k] for k in ("e1","e2",*HIGH))
    strategy = acc["direct_nee"]+acc["direct_bsdf"]
    err = float(np.abs(scatter-strategy).sum()/max(float(scatter.sum()),1e-30))
    assert err<1e-6, err
    data.update(seconds=time.perf_counter()-start,seed=seed,spp=spp,peak_batch_pixel_rgb=peak,
                strategy_accounting_relative_l1=err)
    T.save(path,**data)
    print("REFERENCE",path.name,spp,round(data["seconds"],2),flush=True)
    return data


def guides(lr, cam, variant, view, results, *, selectors=None, persist=True):
    seed = 1966000000+100*variant+view
    rng = T.rng_for(N*4,seed,0)
    sensor = T.L3.sensor(cam,RES)
    ray,pix = lr.gen_rays(sensor,RES,4,rng)
    _,_,ray2,si2,s1,s2,pid,_,active,_ = T.prefix(lr,ray,rng)
    slot,_,_,z = T.slots(lr.ctx,si2,ray2,pid)
    first = np.asarray(s1).reshape(4,*SHAPE[:2])
    first_valid = np.asarray(lr.scene.ray_intersect(ray).is_valid()).reshape(4,*SHAPE[:2])
    ids = np.asarray(slot).reshape(4,*SHAPE[:2])
    okay = np.asarray(active).reshape(4,*SHAPE[:2])
    back = np.asarray(z).reshape(4,*SHAPE[:2])<0
    masks = {"full":np.ones(SHAPE[:2],bool), "native_back_clamp":(okay & back).any(0)}
    if selectors is None:
        selectors = {"body":"^(Shell|Body|Hood|Bumper|Door|Fender|Trunk|Cube)",
                     "wheel_rim_tyre":"rim|tire|tyre|wheel|brake",
                     "floor":"^Floor",
                     "rear_bumper":"bumper|rear",
                     "headlight_reflector":"^lights(Interior__|Reflector|Outline)"}
    import re
    for label,expr in selectors.items():
        indices = [i for i,name in enumerate(lr.shape_ids) if re.search(expr,name,re.I)]
        mask = ((np.isin(first,indices) & first_valid).sum(0)>=3)
        if mask.any():
            masks[label]=mask
    if view==2:
        if not variant:
            masks["fender_parent_16682"] = (okay & (ids//64==16682)).any(0)
            masks["fender_slot_1067650"] = (okay & (ids==1067650)).any(0)
        else:
            m = load_npz(results/"original/regions_cam02.npz")
            masks.update({name:mask for name,mask in m.items() if name.startswith("fender_")})
    if persist:
        T.save(results/("opaque" if variant else "original")/f"regions_cam{view:02d}.npz",**masks)
    return masks


def readout(lr, cam, tables, seed, path):
    if path.exists():
        row = load_npz(path)
        assert int(row["seed"])==seed and int(row["spp"])==128
        return row
    sensor = T.L3.sensor(cam,RES)
    start = time.perf_counter()
    acc = {k:np.zeros(SHAPE,np.float64) for k in ("e1","e2",*(f"high{i}" for i in range(4)),
                                                               *(f"single{i}" for i in range(4)))}
    for seq in range(16):
        rng = T.rng_for(N*8,seed,seq)
        ray,pix = lr.gen_rays(sensor,RES,8,rng)
        a,b,ray2,si2,_,_,pid,throughput,ok,_ = T.prefix(lr,ray,rng)
        slot,*_ = T.slots(lr.ctx,si2,ray2,pid)
        result = {"e1":a,"e2":b}
        for i in range(4):
            for tag in ("high","single"):
                name = f"{tag}{i}"
                result[name] = throughput*T.table_value(tables[name],slot,ok)
        for k,v in sums(result,pix,RES).items():
            acc[k] += v
    out = {k:(v/128).astype(np.float32) for k,v in acc.items()}
    out.update(seed=seed,spp=128,seconds=time.perf_counter()-start)
    T.save(path,**out)
    return out


def verify_native_readout(lr, cam, raw_table):
    size = (80, 45)
    sensor = T.L3.sensor(cam,size)
    seed = 1967000000
    n = size[0]*size[1]
    lr.set_table(raw_table)
    target = lr.frame9(cam,size,4,seed,b=4,sens=sensor).reshape(3,3,size[1],size[0]).transpose(0,2,3,1)
    rng = T.rng_for(n*4,seed,0)
    ray,pix = lr.gen_rays(sensor,size,4,rng)
    a,b,ray2,si2,_,_,pid,throughput,ok,_ = T.prefix(lr,ray,rng)
    slot,*_ = T.slots(lr.ctx,si2,ray2,pid)
    v = sums(dict(e1=a,e2=b,high=throughput*T.table_value(lr.B,slot,ok)),pix,size)
    errors = {k: float(np.abs(v[k]/4-target[i]).sum()/max(float(target[i].sum()),1e-30))
              for i,k in enumerate(v)}
    assert max(errors.values())<1e-6, errors
    return errors


def binned(images, mask, scale):
    values = images * mask[...,None]
    if scale == 1:
        return values[...,mask,:]
    return np.add.reduceat(np.add.reduceat(values,np.arange(0,RES[1],scale),axis=-3),
                           np.arange(0,RES[0],scale),axis=-2)


def precision(arrays):
    mean = arrays.mean(0)
    den = max(float(np.abs(mean).sum()),1e-30)
    err = np.sqrt(arrays.var(0,ddof=1)/len(arrays))
    half = abs(float(arrays[:2].mean(0).sum()-arrays[2:].mean(0).sum()))/den
    return err, half


def comparison(ref, frames, masks):
    # Four independently generated reference maps, four table replicas, four crossed camera streams.
    oracle = np.stack([np.stack([f[f"high{i}"] for i in range(4)]) for f in frames]).astype(np.float64)
    stats = {}
    for region,mask in masks.items():
        if not mask.any():
            continue
        values = {}
        for scale in SCALES:
            r,o = binned(ref,mask,scale),binned(oracle,mask,scale)
            rm,om = r.mean(0),o.mean((0,1))
            den = float(np.abs(rm).sum())
            if den<=0:
                values[scale] = dict(qualified=False,reason="Zero physical HIGH energy")
                continue
            re, half_energy = precision(r)
            tab = np.sqrt(o.mean(0).var(0,ddof=1)/4)
            read = np.sqrt(o.mean(1).var(0,ddof=1)/4)
            interaction = o-o.mean(0)[None]-o.mean(1)[:,None]+om
            crossed = np.sqrt(np.square(interaction).sum((0,1))/144)
            errors = [float(v.sum()/den) for v in (re,tab,read,crossed)]
            residual = om-rm
            rel_l1 = float(np.abs(residual).sum()/den)
            a = o[:2,:2].mean((0,1))-r[:2].mean(0)
            b = o[2:,2:].mean((0,1))-r[2:].mean(0)
            cross = float(np.sum(a*b))
            ref_cross = float(np.sum(r[:2].mean(0)*r[2:].mean(0)))
            qualified = max(errors)<=.10 and half_energy<=.08
            values[scale] = dict(qualified=qualified,supported_residual=qualified and cross>0 and rel_l1>2*sum(errors),
                                 pixel_count=int(mask.sum()),relative_l1=rel_l1,signed_bias=float(residual.sum()/den),
                                 reference_se=errors[0],table_se=errors[1],readout_se=errors[2],interaction_se=errors[3],
                                 ref_half_energy_difference=half_energy,
                                 independent_residual_rms=float(np.sqrt(max(0,cross)/max(ref_cross,1e-30))))
        stats[region] = values
    return stats,oracle


def combine(records):
    counts = np.asarray([int(row["spp"]) for row in records],dtype=np.float64)
    return {k: sum(float(w)*row[k].astype(np.float64) for w,row in zip(counts,records))/counts.sum() for k in KEYS}


def run_camera(lr, cam, view, variant, out, root, tables):
    dst = out/f"cam{view:02d}"
    dst.mkdir(exist_ok=True)
    masks = guides(lr,cam,variant,view,root)
    partitions = [readout(lr,cam,tables,1964000000+1000000*variant+10000*view+r,dst/f"readout{r}.npz") for r in range(4)]
    records = [[] for _ in range(4)]
    ledger = []
    for tier,target in enumerate(PILOTS):
        extra = target-(PILOTS[tier-1] if tier else 0)
        for r,bank in enumerate(records):
            seed = 1961000000+1000000*variant+10000*view+100*r+tier
            bank.append(reference(lr,cam,seed,extra,dst/f"reference_t{tier}_r{r}.npz"))
        reps = [combine(bank) for bank in records]
        high = np.stack([sum(a[k] for k in HIGH) for a in reps])
        scores,oracle = comparison(high,partitions,masks)
        primary = ("full","fender_parent_16682") if view==2 else ("full",)
        # Advance based on reference precision alone. Table/readout precision is reported separately.
        ready = all(scores[region][scale]["reference_se"]<=.10 and
                    scores[region][scale]["ref_half_energy_difference"]<=.08
                    for region in primary if region in scores
                    for scale in SCALES if "reference_se" in scores[region][scale])
        ledger.append(dict(spp_per_replica=target,reference_precision_pass=ready,
                           primary={key:scores.get(key,{}) for key in primary}))
        print("PRECISION",variant,view,target,ready,flush=True)
        if ready:
            break
    mean_ref = {k:rgb_mean([a[k] for a in reps]) for k in KEYS}
    ref_h = high.mean(0)
    table_h = oracle.mean((0,1))
    single = rgb_mean([x[f"single{i}"] for x in partitions for i in range(4)])
    low_native = rgb_mean([x["e1"]+x["e2"] for x in partitions])
    maps = dict(ref_high=ref_h,oracle_high=table_h,signed_high=table_h-ref_h,
                ref_se=np.sqrt(high.var(0,ddof=1)/4),
                table_se=np.sqrt(oracle.mean(0).var(0,ddof=1)/4),
                readout_se=np.sqrt(oracle.mean(1).var(0,ddof=1)/4),
                ref_total=ref_h+mean_ref["e1"]+mean_ref["e2"],oracle_total=table_h+low_native,
                ref_first=mean_ref["e1"],ref_second=mean_ref["e2"],direct_emission=mean_ref["e0"],
                ref_event3_to6=mean_ref["h"],oracle_event3=single,oracle_event4plus=table_h-single)
    more = {}
    if not variant:
        old = load_npz(OWNER/f"cam{view:02d}"/"raw.npz")
        maps.update(nee_reference=old["ref_high"],nee_oracle=old["nee_high"])
        for key,im in (("old_nee_reference",old["ref_high"]),("old_nee_oracle",old["nee_high"])):
            more[key] = dict(relative_l1=float(np.abs(im-ref_h).sum()/ref_h.sum()),
                             signed_bias=float(im.sum()/ref_h.sum()-1))
    T.save(dst/"maps.npz",**{k:v.astype(np.float32) for k,v in maps.items()})
    report = dict(variant=variant,view=view,ladder=ledger,regions=scores,legacy_descriptive=more,
                  reference_replica_paths=[[dict(seed=int(a["seed"]),spp=int(a["spp"]),seconds=float(a["seconds"]),
                                                 peak_batch_pixel_rgb=float(a["peak_batch_pixel_rgb"]),
                                                 accounting_rel_l1=float(a["strategy_accounting_relative_l1"]))
                                            for a in bank] for bank in records],
                  readout_paths=[dict(seed=int(x["seed"]),spp=int(x["spp"]),seconds=float(x["seconds"])) for x in partitions],
                  energy={k:float(y.sum()) for k,y in maps.items() if k in ("ref_high","oracle_high","ref_total","oracle_total",
                             "ref_first","ref_second","direct_emission","oracle_event3","oracle_event4plus")},
                  hashes={p.name:digest(p) for p in sorted(dst.glob("*.npz"))})
    save_json(dst/"metrics.json",report)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("variant",choices=("original","opaque"))
    ap.add_argument("--table-only",action="store_true")
    a = ap.parse_args()
    assert load(a.root/"qualification.json")["passed"]
    variant = int(a.variant=="opaque")
    out = a.root/a.variant
    out.mkdir(exist_ok=True)
    manifest = load(a.root/"owner_scene_validation.json")
    assert manifest["passed"]
    scene = Path(manifest["opaque_path" if variant else "original_path"])
    assert digest(scene)==manifest[("opaque" if variant else "original")+"_xml_sha256"]
    camera_config = Path(manifest["camera_path"])
    assert digest(camera_config)==manifest["cameras_sha256"]
    lr = T.L3.LR3(str(scene))
    files = out if variant else OWNER
    if variant:
        table_samples(lr,out)
        if a.table_only:
            return
    assert not a.table_only
    tables = {}
    table_info = []
    for i in range(4):
        f=files/f"table_{i}.npz"
        z=load_npz(f)
        for tag,key in (("high","native"),("single","f2")):
            tables[f"{tag}{i}"]=T.native_table(lr,z[key])
        table_info.append(dict(sha256=digest(f),seed=int(z["seed"]),spp=int(z["spp"]),
                               accepted=int(z["counts"].sum()),empty_slots=int((z["counts"]==0).sum()),
                               seconds=float(z["seconds"]) if "seconds" in z else None))
    save_json(out/"table_provenance.json",table_info)
    cameras = list(load(camera_config)["cameras"].values())
    probe = load_npz(files/"table_0.npz")["native"]
    errors = {i:verify_native_readout(lr,cameras[i],probe) for i in CAMERAS}
    save_json(out/"readout_identity.json",errors)
    for i in CAMERAS:
        if not (out/f"cam{i:02d}"/"metrics.json").exists():
            run_camera(lr,cameras[i],i,variant,out,a.root,tables)


if __name__ == "__main__":
    main()
