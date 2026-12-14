"""WL131 GR-H3: candidate relation banks substituted into the frozen WL126D H2 consumer (no retraining, no H2 change).

Per WL126D Stage D / E view: the frozen cohort, C0 group and C1 chain (render126d.build, as authenticated by auth126d_131),
the physical half-A / half-B tables (Chain.physical, the WL126D physical seed of the view), and one Coupling per relation
bank, built by the unchanged render126d.Coupling from a bank traced by the unchanged render126d.trace_bank:
  R0  native (WL126D 'native' coupling, unchanged)          R2  dense half A (WL126D 'dense' coupling, unchanged)
  R1  WL129 R-Control offsets 'SA' and 'A' (per patch, seed s)
  R3  gr131 discovery + R3 allocation (seed s)              R4  gr131 R4 plan (seed s; pass-1 identities by adapt131.trace86)
Every candidate bank has 512 rays per receiver in receiver blocks (per = 8 in the Coupling's block convention); its ww is
the ray's cos-weighted solid-angle weight (the Coupling normalises per receiver bin, as for the native and dense banks).
For each coupling and every frozen C1 sender / receiver pair (FF functional, SS pointwise; C1 seeds 1268101, 1268102):
  T = receiver(project(couple(sender(x)))) and its pooled relative L1 against the physical half-B table (as auth126d_131).
python h2sub131.py OUT_DIR --seeds S... [--views V...] [--cap 1024 --tmax 64]
"""
import env131  # noqa: F401  (must be first)
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

import render126d as R
import learn126d as L

import adapt131 as AD
import gr131 as G

REPO = Path(env131.REPO)
SENDERS = (("FF", True), ("SS", False))
C1_SEEDS = (1268101, 1268102)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-30))


def group_by_receiver(recv, r):
    row = G._rows(recv, r["pid"])
    o = np.argsort(row, kind="stable")
    out = {k: (v[o] if isinstance(v, np.ndarray) and len(v) == len(row) else v) for k, v in r.items()}
    cnt = np.bincount(row, minlength=len(recv))
    assert np.all(cnt == G.NB * 8), cnt
    return out


def bank_of(ctx, recv, patches, r, w):
    """render126d.trace_bank with the arm's rays (q = (u, v, z, phi / 2 pi + 1/2) as native_banks) and weights w."""
    z = (r["b"] // G.NPHI + r["u2"].astype(np.float64)) / G.NZ
    f = (r["b"] % G.NPHI + r["u3"].astype(np.float64)) / G.NPHI
    q = np.stack([r["u0"], r["u1"], z, f], 1).astype(np.float32)
    bank = R.trace_bank(ctx, recv, patches, np.asarray(r["b"], np.int64), q)
    bank["ww"] = np.asarray(w, np.float64)
    return bank


def evaluate(ch, cp, x, albedo):
    out = {}
    with torch.no_grad():
        for arm, functional in SENDERS:
            fin, fout, _ = L.ARMS[arm]
            for sd in C1_SEEDS:
                if (arm, sd) not in ch.snd:
                    continue
                b = ch.snd[(arm, sd)](x[fin])
                y = cp.couple(b, fout)
                out[f"{arm}/{sd}"] = ch.rcv[fout](cp.project(y, fout), albedo)[0].cpu().numpy()
    return out


def _sep(a, b):
    a = a / a.abs().sum().clamp_min(1e-30); b = b / b.abs().sum().clamp_min(1e-30)
    return float(0.5 * (a - b).abs().sum())


def witness(cp, bank, max_pairs=64, seed=1310777):
    """Same-cell beam witnesses through the unchanged Coupling (C10): pairs of hit rays in the same (receiver, receiver bin)
    at receiver positions >= 0.3 apart (u + v, patch-normalised) and pairs in the same (sender patch, sender bin) at
    sender positions >= 0.3 apart. Separation = half L1 between the two rays' normalised images: receiver side through Pm
    (functional, distributed over the 441 local cells) and P1 (pointwise per bin); sender side through the rows of Qh
    (functional) and the pointwise gather (h_src, h_sb). 1 = disjoint, 0 = identical."""
    rng = np.random.default_rng(seed)
    hit = np.asarray(bank["hit"], np.int64)
    if not len(hit):
        return dict(receiver_pairs=0, sender_pairs=0)
    qh = np.asarray(bank["q"])[hit]; bn = np.asarray(bank["bn"])[hit]
    rr = cp.hit_r.cpu().numpy()
    sq = np.asarray(bank["sq"]); src = np.asarray(bank["src"]); sb = np.asarray(bank["sb"])
    out = {}

    def pairs(key, pos):
        o = np.lexsort((np.arange(len(key)), key))
        ks = key[o]
        st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        en = np.r_[st[1:], len(ks)]
        found = []
        for g in rng.permutation(len(st)):
            idx = o[st[g]:en[g]]
            if len(idx) < 2:
                continue
            d = np.abs(pos[idx][:, None, :] - pos[idx][None, :, :]).sum(-1)
            i, j = np.unravel_index(np.argmax(d), d.shape)
            if d[i, j] >= 0.3:
                found.append((idx[i], idx[j]))
            if len(found) >= max_pairs:
                break
        return found

    H = len(hit)
    pr = pairs(rr * G.NB + bn, qh[:, :2].astype(np.float64))
    sf, ss = [], []
    for i, j in pr:
        Y = torch.zeros((H, 2), device=cp.q.device); Y[i, 0] = 1; Y[j, 1] = 1
        ef = cp.Pm @ Y; e1 = cp.P1 @ Y
        sf.append(_sep(ef[:, 0], ef[:, 1])); ss.append(_sep(e1[:, 0], e1[:, 1]))
    out.update(receiver_pairs=len(pr), receiver_sep_functional=float(np.mean(sf)) if sf else None,
               receiver_sep_pointwise=float(np.mean(ss)) if ss else None)
    ps = pairs(src.astype(np.int64) * G.NB + sb, sq[:, :2].astype(np.float64))
    crow, col, val = cp.Qh.crow_indices().cpu().numpy(), cp.Qh.col_indices().cpu().numpy(), cp.Qh.values().cpu().numpy()
    sf = []
    for i, j in ps:
        ra = dict(zip(col[crow[i]:crow[i + 1]], val[crow[i]:crow[i + 1]]))
        rb = dict(zip(col[crow[j]:crow[j + 1]], val[crow[j]:crow[j + 1]]))
        keys = sorted(set(ra) | set(rb))
        a_ = torch.tensor([ra.get(k, 0.0) for k in keys], dtype=torch.float64)
        b_ = torch.tensor([rb.get(k, 0.0) for k in keys], dtype=torch.float64)
        sf.append(_sep(a_, b_))
    hs, hb = cp.h_src.cpu().numpy(), cp.h_sb.cpu().numpy()
    out.update(sender_pairs=len(ps), sender_sep_functional=float(np.mean(sf)) if sf else None,
               sender_sep_pointwise=float(np.mean([0.0 if (hs[i] == hs[j] and hb[i] == hb[j]) else 1.0 for i, j in ps])) if ps else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--views", nargs="*", default=None)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--tmax", type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    full = json.loads((REPO / "experiments" / "ecro_dft126d" / "protocol126D.json").read_text())
    proto = full["stageD"]
    c0p = dict(full["stageC0"], dev_banks=0)
    c0_root = REPO / full["stageC1"]["c0_root"]
    specs = proto["views"]
    order = [s["view"] for s in specs]
    env131.configure()
    env131.record_digest_mismatch()
    cache, canon = {}, {}
    dev = "cuda"
    for s in specs:
        if a.views and s["view"] not in a.views:
            continue
        fo = out / f"h2sub_{s['view']}.json"
        if fo.exists():
            continue
        t_view = time.time()
        ix = order.index(s["view"])
        E = R.build(s, c0p, c0_root, cache, None)
        co, g, ch = E["co"], E["g"], E["ch"]
        ctx, recv, patches = co.ctx, np.asarray(co.recv), np.asarray(co.patches)
        lut = {int(q): i for i, q in enumerate(co.patches)}
        er = s["family"] == "er"
        v = None if er else dict(R.registry()[s["registry"]])
        cfg = R.view_light(s, g, v)
        kind = "light" if er else "sss"
        cfgd = {"lights": cfg}
        x, _ = ch.inputs(kind, cfgd)
        seed = proto["physical_seed_base"] + ix * 104729
        _, TP, _ = ch.physical(kind, cfgd, seed, c0p["sss_draws"])
        tp = torch.stack(TP).cpu().numpy()
        row = dict(view=s["view"], geometry=s["geometry"], physical_seed=seed, precision_halfA_vs_B=rel(tp[0], tp[1]),
                   receivers=int(len(recv)), sources=int(len(patches)), arms={}, discovery={}, timing={}, env=env131.device())

        def score(name, cp, extra, bank=None):
            T = evaluate(ch, cp, x, co.albedo)
            if bank is not None:
                extra = dict(extra, witness=witness(cp, bank))
            ent = {k: dict(err_vs_TB=rel(Tn, tp[1]), err_vs_TA=rel(Tn, tp[0]), table=R.table_errors(torch.as_tensor(Tn, device=TP[1].device), TP[1]))
                   for k, Tn in T.items()}
            ent.update(extra)
            row["arms"][name] = ent
            np.savez_compressed(out / f"T_{s['view']}_{name}.npz", **{k.replace("/", "_"): v_ for k, v_ in T.items()})

        score("R0", ch.cpl["native"], dict(sizes=ch.cpl["native"].nbytes()), R.native_banks(ctx, recv, patches))
        score("R2", ch.cpl["dense"], dict(sizes=ch.cpl["dense"].nbytes()))
        # discovery on this geometry (canonical topology: E2_T0 centroids for both E2 geometries)
        t0 = time.time()
        px = AD.proxies86(ctx.G)
        ck = "E2" if s["geometry"].startswith("E2") else s["geometry"]
        if ck not in canon:
            canon[ck] = px.c.copy() if s["geometry"] != "E2_T1" else None
        cc = canon[ck] if canon[ck] is not None else px.c
        H = G.Hierarchy(px.obj, cc)
        nodes = H.refit(px)
        recs = G.discover(px, H, nodes, recv, a.cap, dev)
        recs["kleaf"] = H.KLEAF[recs["node"].cpu().numpy()]
        fp = G.footprints(px, nodes, recs, dev)
        c = G.bin_weights(fp, recs, len(recv), dev).cpu().numpy()
        torch.cuda.synchronize()
        row["discovery"] = dict(recs["stats"], seconds=time.time() - t0, canonical_from_T0=canon[ck] is not None)

        def trace_p1(p):
            return AD.trace86(ctx, p["pid"], p["b"], p["u0"], p["u1"], p["u2"], p["u3"], patches, None, False, 0, 0,
                              response=False)

        for sd in a.seeds:
            for kindc in ("SA", "A"):
                t0 = time.time()
                off = AD.control_offsets(kindc, ctx.N, sd)[:, recv]
                k = np.arange(G.NB * 8)
                r1 = dict(pid=np.repeat(recv, len(k)), b=np.tile(k // 8, len(recv)), u0=off[0].ravel(), u1=off[1].ravel(),
                          u2=off[2].ravel(), u3=off[3].ravel())
                z = (r1["b"] // G.NPHI + r1["u2"].astype(np.float64)) / G.NZ
                bk = bank_of(ctx, recv, patches, r1, z * G.DOMEGA / 8)
                cp = R.Coupling(co, [bk], 8, lut)
                score(f"R1_{kindc}_s{sd}", cp, dict(build_s=time.time() - t0, sizes=cp.nbytes()), bk if sd == a.seeds[0] else None)
            t0 = time.time()
            r3 = G.stratified_rays(G.apportion(512, c), recv, sd, 3)
            r3 = group_by_receiver(recv, r3)
            bk = bank_of(ctx, recv, patches, r3, r3["w"])
            cp = R.Coupling(co, [bk], 8, lut)
            score(f"R3_s{sd}", cp, dict(build_s=time.time() - t0, sizes=cp.nbytes()), bk if sd == a.seeds[0] else None)
            t0 = time.time()
            r4, st4, _ = G.r4_plan(recv, recs, fp, H, sd, 512, a.tmax, trace_p1, dev)
            r4 = group_by_receiver(recv, r4)
            bk = bank_of(ctx, recv, patches, r4, r4["w"])
            cp = R.Coupling(co, [bk], 8, lut)
            score(f"R4_s{sd}", cp, dict(st4, build_s=time.time() - t0, sizes=cp.nbytes()), bk if sd == a.seeds[0] else None)
            print(s["view"], "seed", sd, "done", flush=True)
        row["seconds"] = time.time() - t_view
        fo.write_text(json.dumps(row, indent=1, default=float))
        print(s["view"], json.dumps({k: {kk: round(vv["err_vs_TB"], 4) for kk, vv in v_.items() if isinstance(vv, dict) and "err_vs_TB" in vv}
                                     for k, v_ in row["arms"].items()}), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
