"""Frozen-checkpoint Stage B/C probes. Run in the historical WL115 stack."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORIGINAL = Path(r"C:\Projects\ReST-GI")
CAR_ROOT = ORIGINAL / "results/ecro_sr115/primary"
if not (CAR_ROOT / "stageC/CAR1/model.pt").is_file():
    CAR_ROOT = Path(r"C:\Projects\rep115\repo\results\ecro_sr115\primary")
REF_ROOT = ORIGINAL / "results/ecro_sr115/primary"
GLOSSY_ROOT = ORIGINAL / "results/ecro86/results/models"
sys.path.insert(0, str(HERE.parent / "ecro_rt117"))
os.environ.setdefault("RT117_REP_STACK", "orig")
import rt117_rep as RP
import gen117 as GG
from factors123c import (angular_stencil, controls, final_outputs, interpolate, native_response,
                        outgoing, pre_head, pre_queries, ray_reduce, refined_lookup, refined_table, tensor_bytes)
from relation123c import flight, verify_discrete

DEV = torch.device("cuda")
T, C = RP.T, RP.C
NPHI, NZ, NB, KAPPA = T.S.NPHI, T.S.NZ, T.S.NB, T.S.KAPPA
CHUNK = 32768
PRIMARY_DRAWS = 256
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float64)
TAU = 1e-5


def identity(tag):
    return (CAR_ROOT / f"stageC/{tag}/model.pt") if tag.startswith("CAR") else GLOSSY_ROOT / f"ecro_s{tag}.pt"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def loads(workload, ck, ms):
    t0 = time.perf_counter()
    path = identity(ck)
    is_car = ck.startswith("CAR")
    if is_car:
        C.C112.REPO = ORIGINAL
        g, l = C.fixture(workload)
        RP.ARMS[ck] = (path, "car")
        m, kind = RP.load_model(ck)
        RP.sync()
        ms["load_checkpoint_ms"] = (time.perf_counter() - t0) * 1000
        rep = RP.Rep(g, m, kind, RP.PT.Lights(l), ms)
        rep.module = T
        rep.config = (g, l)
        return rep
    import pt86
    g, light_key = pt86.config(workload)
    l = pt86.S.FX["light_sets"][light_key]
    model = RP.M.ECRO().to(DEV)
    model.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
    model.eval()
    RP.sync()
    ms["load_checkpoint_ms"] = (time.perf_counter() - t0) * 1000
    ctx = pt86.Ctx(g)
    light = pt86.Lights(l)
    hits, bins, _ = ctx.state_rays()
    gs = RP.M.GeoState(ctx.G, hits, bins, DEV)
    src = torch.as_tensor(ctx.source(light), device=DEV).unsqueeze(0)
    return SimpleNamespace(ctx=ctx, module=pt86, kind="coarse", model=model, gs=gs, src=src, light=light, config=(g, l))


def timed(fn, repeats=5):
    v = fn()
    RP.sync()
    ms = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        RP.sync()
        ms.append((time.perf_counter() - t) * 1000)
        del out
    return v, statistics.median(ms)


def rel(a, b):
    return float((a.double() - b.double()).abs().sum() / b.double().abs().sum().clamp(min=1e-20))


def array(x):
    return x.detach().cpu().numpy()


def l1(p, q, weight=None):
    a, d = np.abs(p-q), np.abs(q)
    if weight is not None:
        a, d = a * weight[:, None], d * weight[:, None]
    return float(a.sum() / max(d.sum(), 1e-20))


def physical_metrics(pred, ref, weight):
    x, y = 0.5*(ref[0]+ref[1]), pred
    ls = [l1(y, r, weight) for r in ref]
    flux = float((y * weight[:, None]).sum() / max((x * weight[:, None]).sum(), 1e-20))
    return {"rel_l1": l1(y, x, weight), "split_rel_l1": ls, "flux_ratio": flux,
            "ref_split_relative_l1": l1(ref[0], ref[1], weight), "signal": float((x * weight[:, None]).sum())}


def shape_metrics(values, target, xyz, wt):
    # Fixed reporting strata only: 32 azimuth sectors and 8 z bands, two diagnostic subdivisions per trained bin.
    phi = (np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) * (2*NPHI/(2*np.pi))
    z = np.clip((xyz[:, 2] * 2*NZ).astype(int), 0, 2*NZ-1)
    cell = z * (2*NPHI) + phi.astype(int) % (2*NPHI)
    bins = 4*NZ*NPHI
    p = np.bincount(cell, weights=(values @ LUMA)*wt, minlength=bins)
    q = np.bincount(cell, weights=(target @ LUMA)*wt, minlength=bins)
    return {"unit_flux_l1": float(np.abs(p/max(p.sum(),1e-20) - q/max(q.sum(),1e-20)).sum()),
            "peak_cell": int(p.argmax()), "ref_peak_cell": int(q.argmax()),
            "peak_on_reference_cell_ratio": float(p[q.argmax()] / max(q.max(), 1e-20)),
            "histogram": p.reshape(2*NZ, 2*NPHI).tolist(), "ref_histogram": q.reshape(2*NZ, 2*NPHI).tolist()}


def contracts(rep, gen, token, f, u, query, xyz, table_controls, outs):
    m, gs = rep.model, rep.gs
    ps = torch.arange(gs.N, device=DEV)[:, None].expand(-1, NB).reshape(-1)
    bs = torch.arange(NB, device=DEV).repeat(gs.N)
    d = m.bin_dirs[bs]
    vv = pre_queries(m, token, f, u, ps, bs, d, NZ, NPHI, CHUNK)
    brute = outgoing(f["a"][ps, bs], u[ps])
    compare = {"trained_centre_rel_l1": rel(vv, brute), "post_head_factor_vs_radiance": rel(table_controls[1], table_controls[2]),
               "native_final_reduction": max(rel(a, b) for a,b in zip(outs, gen.outputs(f, gs, rep.src)) if a is not None)}
    dirs = torch.tensor([[-0.6, 0.000001, 0.8], [-0.6, -0.000001, 0.8],
                         [0.000001, 0, 1.0], [0, 0.000001, 1.0]], device=DEV)
    ids, a, pole = angular_stencil(dirs, NZ, NPHI)
    emb = interpolate(m.bin_emb, ids, a, pole, NPHI)
    compare["seam_embedding_max_abs"] = float((emb[0]-emb[1]).abs().max())
    compare["pole_embedding_max_abs"] = float((emb[2]-emb[3]).abs().max())
    compare["weight_sum_max_abs"] = float((a.sum(1) + pole - 1).abs().max())
    # A disjoint split in the existing source field probes actual linear response.
    s0 = rep.src.clone()
    s0[:, ::2] = 0
    u0 = native_response(f, gs, s0)[0]
    u1 = native_response(f, gs, rep.src-s0)[0]
    pp, bn = query[0][:32768], query[1][:32768]
    xyz = xyz[:len(pp)]
    run = lambda uu: pre_queries(m, token, f, uu, pp, bn, xyz, NZ, NPHI, CHUNK)
    compare["pre_head_source_superposition"] = rel(run(u0)+run(u1), run(u))
    compare["pre_head_nonnegative"] = bool((run(u) >= 0).all())
    verify = {"float_relative_limit": TAU, "seam_abs_limit": 5e-5, "nonnegative": compare.pop("pre_head_nonnegative")}
    verify.update(compare)
    verify["all_pass"] = (verify["nonnegative"] and all(compare[k] <= TAU for k in (
        "trained_centre_rel_l1","post_head_factor_vs_radiance","native_final_reduction",
        "weight_sum_max_abs","pre_head_source_superposition"))
        and max(compare["seam_embedding_max_abs"], compare["pole_embedding_max_abs"]) <= verify["seam_abs_limit"])
    return verify


@torch.no_grad()
def run(root, workload, ck, draws):
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"{workload}_{ck}.json"
    if out.exists():
        return
    ms = {}
    rep = loads(workload, ck, ms)
    m, gs, src = rep.model, rep.gs, rep.src
    gen = GG.Gen117(m, rep.kind)
    cache, ms["gen_prepare_ms"] = timed(lambda: gen.prepare(gs))
    token, ms["token_generation_ms"] = timed(lambda: gen.tokens(gs, cache))
    f, ms["factor_generation_ms"] = timed(lambda: gen.factors(gs, cache))
    u1, ms["source_projection_ms"] = timed(lambda: native_response(f, gs, src))
    u = u1[0]
    _, ms["original_relation_build_ms"] = timed(rep.ctx.state_rays, 3)
    address, ms["capture_native_metadata_ms"] = timed(lambda: flight(rep), 3)
    checks = verify_discrete(rep, address)
    print("Metadata and native address check", workload, ck, checks, flush=True)
    position = to_gpu(address["position"])
    local = to_gpu(address["local"])
    slices = to_gpu(address["loc"], torch.long)
    pid = to_gpu(address["hit"][address["loc"]], torch.long)
    bn = to_gpu(address["bn"][address["loc"]], torch.long)
    coded = ((local[:,2]*NZ).floor().long().clamp(0,NZ-1)*NPHI +
             ((torch.atan2(local[:,1],local[:,0])+np.pi)*(NPHI/(2*np.pi))).floor().long().clamp(0,NPHI-1))
    checks["continuous_to_bin_matches"] = float((coded==bn).float().mean())
    checks["direction_unit_max_abs"] = float((torch.linalg.vector_norm(local,dim=1)-1).abs().max())
    checks["nonfront_centre_frame_queries"] = int((local[:,2] <= 0).sum())
    rays = (pid, bn)
    f0, ms["h1_control_generation_ms"] = timed(lambda: controls(m,f,u,*rays,local,NZ,NPHI,CHUNK), 3)
    e0 = ray_reduce(f0[0],m,gs.N,NB,KAPPA,slices)
    native = final_outputs(f,gs,u1,e0)
    test = contracts(rep,gen,token,f,u,rays,local,f0,native)
    test.update(checks)
    test["all_pass"] &= checks["continuous_to_bin_matches"] >= 0.99999 and checks["direction_unit_max_abs"] <= 1e-5
    if not test["all_pass"]:
        raise RuntimeError(f"focused contracts failed {test}")

    def build_direction():
        pieces = [angular_stencil(local[i:i+CHUNK], NZ, NPHI) for i in range(0,len(local),CHUNK)]
        return tuple(torch.cat(x,dim=0) for x in zip(*pieces))

    _, ms["h1_direction_address_ms"] = timed(build_direction)
    hz, ms["h1_pre_head_and_response_ms"] = timed(lambda: pre_queries(m,token,f,u,*rays,local,NZ,NPHI,CHUNK))
    sender = dict(coarse=f0[0], post_radiance=f0[1], post_factor=f0[2], pre_head=hz)
    state = {"continuous_direction_bytes": tensor_bytes(local),
             "relation_alignment_index_bytes": tensor_bytes(slices), "optional_raw_positions_bytes": tensor_bytes(position),
             "tokens_bytes": tensor_bytes(token), "coarse_factor_bytes": tensor_bytes(f["a"]),
             "coarse_sender_table_bytes": gs.N*NB*3*4}
    if rep.kind == "car":
        sub, chil = to_gpu(address["sub"],torch.long), to_gpu(address["child"],torch.long)
        weight = to_gpu(rep.extra["w"])
        coarse_rows = torch.full((gs.N,), -1, device=DEV, dtype=torch.long)
        coarse_rows[gs.sup] = torch.arange(len(gs.sup), device=DEV)
        arow = torch.full((gs.N, 16), -1, device=DEV, dtype=torch.long)
        arow[gs.act_pid, gs.act_sub] = torch.arange(len(gs.act_pid), device=DEV)
        t2, ms["h2_sender_table_ms"] = timed(lambda: refined_table(f,m,gs,u))
        def lookup():
            return refined_lookup(f,u,*rays,sub,chil,weight,arow,coarse_rows,t2)
        sender["refined"] , ms["h2_sender_gather_ms"] = timed(lookup)
        def h2_response(uu):
            return refined_lookup(f,uu,*rays,sub,chil,weight,arow,coarse_rows,refined_table(f,m,gs,uu))
        v0 = src.clone()
        v0[:,::2] = 0
        ua, ub = native_response(f,gs,v0)[0], native_response(f,gs,src-v0)[0]
        test["refined_source_superposition"] = rel(h2_response(ua)+h2_response(ub),sender["refined"])
        test["refined_nonnegative"] = bool((sender["refined"] >= 0).all())
        test["all_pass"] &= test["refined_source_superposition"] <= TAU and test["refined_nonnegative"]
        state.update(h2_observed_subchild_packed_bytes=address["sub"].nbytes+address["child"].nbytes,
                     h2_materialized_subchild_index_bytes=tensor_bytes(sub)+tensor_bytes(chil),
                     h2_materialized_sender_table_bytes=sum(tensor_bytes(x) for x in t2),
                     existing_refined_head_state_bytes=tensor_bytes(f["a_sub"])+tensor_bytes(f["a_ch"]))
    ref_path = root / f"physical_{workload}_d{draws}.npz"
    if ref_path.exists():
        with np.load(ref_path) as z:
            rays_ref = {k:z[k] for k in z.files}
    else:
        rays_ref = flight(rep,ref_draws=draws,seed=1323000000+len(workload)*3003+sum(ord(a) for a in workload)*701)
        np.savez(ref_path, **{k:rays_ref[k] for k in ("ref","loc","position","bad_origins")})
    ref = rays_ref["ref"]
    if not np.array_equal(rays_ref["loc"], address["loc"]) or not np.array_equal(rays_ref["position"], address["position"]):
        raise RuntimeError("Physical labels are not on the same ray samples")
    print("Direct physical reference finished", workload, ck, flush=True)
    e, ms["flight_weighted_reduce_ms"] = timed(lambda: ray_reduce(sender["pre_head"],m,gs.N,NB,KAPPA,slices))
    es = {k:ray_reduce(v,m,gs.N,NB,KAPPA,slices) for k,v in sender.items()}
    ep = [ray_reduce(to_gpu(r),m,gs.N,NB,KAPPA,slices) for r in ref]
    sids = address["sid"]
    rcv = address["loc"] // (NB*KAPPA)
    site = rep.ctx.G.PC[rcv]
    wt = array(m.rw)[address["loc"] % (NB*KAPPA)]
    if rep.kind == "car":
        center = np.asarray(rep.config[0]["S"]["c"])
        near = (rep.ctx.G.PSID[rcv] == 0) & (np.linalg.norm(site[:,:2]-center[:2],axis=1) <= 0.38)
        region = (sids == T.S.SID_SPHERE) & near
        shape_name = "sphere_to_near_floor"
        fallback = (sids == T.S.SID_SPHERE)
        target = region if region.sum() >= 32 and ref[:,region].sum() > 1e-6 else fallback
        target_receiver = np.unique(rcv[target])
    else:
        target = sids == 5
        target_receiver = np.unique(rcv[target])
        shape_name = "sharp_panel"
    if not target.any():
        raise RuntimeError("No physically qualified target sender queries")
    wtarget = address["loc"][target]
    # Isolate transport from the target sender class spatially and carry it through the original weighted gather.
    et = {k:ray_reduce(v[target],m,gs.N,NB,KAPPA,to_gpu(wtarget,torch.long)) for k,v in sender.items()}
    epr = [ray_reduce(to_gpu(r[target]),m,gs.N,NB,KAPPA,to_gpu(wtarget,torch.long)) for r in ref]
    direct, e1, shapes = {}, {}, {}
    for arm, pred in sender.items():
        pp = array(pred)
        direct[arm] = {"all":physical_metrics(pp,ref,wt),
                       "target":physical_metrics(pp[target],ref[:,target],wt[target])}
        e1[arm] = {"all":physical_metrics(array(es[arm]).reshape(-1,3),np.asarray([array(v).reshape(-1,3) for v in ep]),np.ones(gs.N*NB)),
                   "target":physical_metrics(array(et[arm])[target_receiver].reshape(-1,3),np.asarray([array(v)[target_receiver].reshape(-1,3) for v in epr]),np.ones(len(target_receiver)*NB))}
        shapes[arm] = shape_metrics(pp[target],ref[:,target].mean(0),address["local"][target],wt[target])
    if rep.kind == "car":
        # The spatial diagnostic uses original dense child addresses, not learned or finer state.
        k = address["hit"][address["loc"]][target] * 16 + address["sub"][target]
    else:
        k = address["hit"][address["loc"]][target]
    wt0 = wt[target]
    base = np.bincount(k, weights=(ref[:,target].mean(0) @ LUMA)*wt0)
    bp = int(base.argmax())
    for arm, pred in sender.items():
        pol = np.bincount(k, weights=(array(pred)[target] @ LUMA)*wt0, minlength=len(base))
        shapes[arm]["spatial_peak_address"] = int(pol.argmax())
        shapes[arm]["spatial_ref_peak_address"] = bp
        shapes[arm]["spatial_unit_flux_l1"] = float(np.abs(pol/max(pol.sum(),1e-20)-base/max(base.sum(),1e-20)).sum())
    results = {"workload":workload,"checkpoint":ck,"checkpoint_sha256":sha(identity(ck)), "checks":test,
               "target":shape_name,"target_count":int(target.sum()),"target_receivers":len(target_receiver),
               "physical_reference":{"samples_per_half_at_sss":draws,"bad_origin_counts":np.asarray(rays_ref["bad_origins"]).tolist()},
               "direct":direct,"e1":e1,"shape":shapes,"cost_ms":ms,"state_bytes":state}
    results["native_vs_pre_rel_l1"] = rel(sender["pre_head"],sender["post_radiance"])
    if "refined" in sender:
        results["e1_refined_changes_rel_l1"] = rel(es["refined"],es["coarse"])
    yn, ms["receiver_consumption_and_final_table_ms"] = timed(lambda: final_outputs(f,gs,u1,e0))
    # Retain table arms for admitted downstream use. No post-result change of estimator.
    output_tables = {k:final_outputs(f,gs,u1,v) for k,v in es.items() if k in ("coarse","pre_head","refined")}
    table_path = root / f"tables_{workload}_{ck}.npz"
    if rep.kind == "car":
        meta = rep.table_meta_b3()
        tab = {"pc":array(output_tables["coarse"][0][0]), "native":array(rep.table_b3(output_tables["coarse"],meta)),
               "h1":array(rep.table_b3(output_tables["pre_head"],meta)), "h2_intermediate":array(output_tables["refined"][0][0]),
               "h2_both":array(rep.table_b3(output_tables["refined"],meta)),
               "Kp":np.asarray(meta["Kp"]), "off":np.asarray(meta["off"])}
        np.savez(table_path, **tab)
    else:
        np.savez(table_path, **{k:array(v[0][0]) for k,v in output_tables.items()})
    test["all_pass"] &= all(bool(torch.isfinite(v).all() and (v>=0).all()) for v in sender.values())
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results,indent=1),encoding="utf-8")
    tmp.replace(out)
    print("DONE",workload,ck,flush=True)


def to_gpu(x, dtype=torch.float32):
    return torch.as_tensor(np.array(x, copy=True), dtype=dtype, device=DEV)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("workload")
    p.add_argument("checkpoint")
    p.add_argument("--draws",type=int,default=PRIMARY_DRAWS)
    args=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    run(args.root,args.workload,args.checkpoint,args.draws)
