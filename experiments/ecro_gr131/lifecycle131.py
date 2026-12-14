"""WL131 GR-H4: persistent relation lifecycle under rigid edits (B1-Q cases; WL129 Module G edits + WL129A R1 sequence).

State of an arm at a pose (every patch is a receiver):
  records      (receiver, node, unresolved) + touched object roots (receiver, object)  [discovery, gr131.discover]
  c            key density [N, 64]                                                    [gr131.bin_weights]
  R3           counts [N, 64]; rays (canonical ids (receiver, 3, bin, j)) + trace (hit, hbin, t, flags, segment)
  R4           pass 1 = R3 rule at budget/2 (ids (receiver, 41, bin, j)) + trace; techniques; n_def;
               pass 2 rays (defensive (receiver, 42, bin, j), relation (receiver, 1042, node, j)) + trace
Selective update from the stored previous state and the poses only (never a full rebuild):
  D  = receivers on a mover | receivers that touched a mover root at T_prev (stored) | at T_cur (mover-only traversal)
  records of D rediscovered in full; c of D recomputed; counts of D recomputed; rays of receivers whose counts changed
  regenerated (same canonical ids); every stored ray kept unless the WL129A legitimate rule invalidates it:
      origin patch on a mover | stored hit on a mover | stored segment meets the T_prev or T_cur mover box (+1 mm)
      | stored flag residual (bit 2)
  R4: pass-2 techniques recomputed for D and for receivers with a retraced pass-1 ray; regenerated pass-2 rays with the
  same id and the same offsets keep their stored trace under the same rule.
Verification at every step: the selective (chained) state equals a fresh rebuild at the same pose, field for field
(bitwise). The carrier's geometry update (poses, coincidence tables by full detection) is shared by both and is not
relation state.
Amendment 1 item 2 (owner-approved 2026-12-14): the persistent ray trace is (hit, hbin with the sentinel MISS_HBIN where
hit < 0, t, flags bits 0 / 2 / 3, segment); the raw miss-ray hbin and flags bit 1 are diagnostic fields, compared and reported
separately (compare()['raw_diagnostic']). Bitwise equality of every persistent field is unchanged.
Usage: lifecycle131.py CASE OUT_DIR [--seed S --budget 512 --tmax 64 --cap 1024 --edits ID ...]"""
import envb1_131 as EB  # noqa: F401  (must be first)
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import eval_b1_131 as V
import gr131 as G

MG = EB.MG
FQ = None
PAD = 0.001
TRACE_FIELDS = ("hit", "hbin", "t", "flags", "seg")
RAY_FIELDS = ("pid", "b", "u0", "u1", "u2", "u3", "w")
# Amendment 1, item 2 (2026-12-14, owner-approved): the persistent relation state holds only semantically defined fields.
#   hbin on a ray without a patch hit (hit < 0: miss or one-sided back hit) is undefined: B1-Q bins it in patch 0's frame
#   (adapt131._csa_receiver, pu = max(ph_q, 0)), so it follows patch 0's pose; no consumer reads it (E1 / dense / C2 /
#   CSA / lifecycle accounting read hbin only where hit >= 0). Persistent value: the documented sentinel MISS_HBIN.
#   flags bit 1 ('CSA canonical primitive != the primitive Mitsuba reported') depends on which coincident triangle the
#   rebuilt BVH reports; hit, t and the end point are canonical and unchanged. It is read only by the CSA statistics and
#   the C2 raw-statement authentication (both on raw traces), never by E1, R4 planning or invalidation. It leaves the
#   persistent state (persistent flags keep bits 0 coincident, 2 residual, 3 tie; the residual bit drives invalidation).
# The raw values are kept per ray as diagnostic fields (DIAG_FIELDS), carried and retraced exactly like the persistent
# fields, compared and reported separately (compare()['raw_diagnostic']), and excluded from 'exact' and state_hash.
MISS_HBIN = 255
STATE_FLAG_MASK = 0b1101
DIAG_FIELDS = ("raw_hbin", "diag_bit1")
ALL_TRACE = TRACE_FIELDS + DIAG_FIELDS


def edits_for(case):
    if case == "R1":
        import fixQ129a
        return fixQ129a.EDITS
    return MG.PROTO["moduleG"]["edits"][case]


def rkey(ident):
    pid, pas, th, fo = (ident[:, k].astype(np.int64) for k in range(4))
    assert pid.max(initial=0) < (1 << 17) and pas.max(initial=0) < 4096 and th.max(initial=0) < (1 << 20) \
        and fo.max(initial=0) < 1024
    return ((pid * 4096 + pas) * (1 << 20) + th) * 1024 + fo


def tic():
    torch.cuda.synchronize()
    return time.perf_counter()


class Life:
    def __init__(self, case, cap, seed, budget, tmax):
        self.cs = V.B1Case(case, cap, 1, 0)
        self.case, self.cap, self.seed, self.budget, self.tmax = case, cap, seed, budget, tmax
        self.N = self.cs.N
        self.P = np.arange(self.N, dtype=np.int64)
        self.dev = self.cs.dev

    # ------------------------------------------------------------------ helpers
    def trace(self, r):
        t = self.cs.trace(r, seg=True)
        return canonical_trace(t)

    def recs_torch(self, ri, node, unres):
        d = self.dev
        return dict(recv=torch.as_tensor(ri, device=d), ri=torch.as_tensor(ri, device=d), node=torch.as_tensor(node, device=d),
                    unresolved=torch.as_tensor(unres, device=d), kleaf=self.cs.H.KLEAF[node])

    def merged(self, r, tr):
        out = {k: r[k] for k in RAY_FIELDS}
        out["key"] = rkey(r["ident"])
        out.update(tr)
        o = np.argsort(out["key"], kind="stable")
        out = {k: v[o] for k, v in out.items()}
        assert np.all(np.diff(out["key"]) > 0), "canonical sample ids are unique"
        return out

    # ------------------------------------------------------------------ fresh rebuild
    def fresh(self):
        T = {}
        cs, P, dev = self.cs, self.P, self.dev
        t0 = tic()
        recs = G.discover(cs.px, cs.H, cs.nodes, P, self.cap, dev)
        recs["kleaf"] = cs.H.KLEAF[recs["node"].cpu().numpy()]
        T["discover"] = tic() - t0; t0 = tic()
        fp = G.footprints(cs.px, cs.nodes, recs, dev)
        c = G.bin_weights(fp, recs, self.N, dev).cpu().numpy()
        T["footprint_c"] = tic() - t0
        S = dict(ri=recs["ri"].cpu().numpy(), node=recs["node"].cpu().numpy(), unres=recs["unresolved"].cpu().numpy(),
                 touched=np.stack([recs["touched"].cpu().numpy(), recs["touched_obj"].cpu().numpy()], 1), c=c)
        S["stats"] = recs["stats"]
        t0 = tic()
        S["cnt3"] = G.apportion(self.budget, c)
        r3 = G.stratified_rays(S["cnt3"], P, self.seed, 3)
        S["cnt1"] = G.apportion(self.budget // 2, c)
        p1 = G.stratified_rays(S["cnt1"], P, self.seed, 41, 0.5)
        T["raygen_r3_p1"] = tic() - t0; t0 = tic()
        t3 = self.trace(r3); t1 = self.trace(p1)
        T["trace_r3_p1"] = tic() - t0; t0 = tic()
        p2, tech, ndef, st = G.r4_pass2(P, recs, fp, cs.H, c, p1, t1, self.seed, self.budget, self.tmax, dev)
        T["r4_pass2_plan"] = tic() - t0; t0 = tic()
        t2 = self.trace(p2)
        T["trace_p2"] = tic() - t0
        S["r3"] = self.merged(r3, t3); S["p1"] = self.merged(p1, t1); S["p2"] = self.merged(p2, t2)
        S["tech"] = tech_global(tech, P); S["ndef"] = ndef
        del recs, fp
        torch.cuda.empty_cache()
        S["timing"] = T
        return S

    # ------------------------------------------------------------------ selective update
    def selective(self, prev, movers, boxes):
        cs, P, dev = self.cs, self.P, self.dev
        T, A = {}, {}
        obj = cs.px.obj
        movmask = np.isin(np.arange(int(obj.max()) + 1), movers)
        t0 = tic()
        tm = G.discover(cs.px, cs.H, cs.nodes, P, self.cap, dev, objects=np.asarray(movers))
        t_cur = np.unique(tm["touched"].cpu().numpy())
        t_prev = np.unique(prev["touched"][movmask[prev["touched"][:, 1]], 0])
        D = np.unique(np.concatenate([P[movmask[obj]], t_prev, t_cur]))
        T["mover_traversal"] = tic() - t0; t0 = tic()
        rD = G.discover(cs.px, cs.H, cs.nodes, D, self.cap, dev)
        rD["kleaf"] = cs.H.KLEAF[rD["node"].cpu().numpy()]
        T["rediscover"] = tic() - t0; t0 = tic()
        fpD = G.footprints(cs.px, cs.nodes, rD, dev)
        cD = G.bin_weights(fpD, rD, len(D), dev).cpu().numpy()
        T["footprint_c"] = tic() - t0
        A.update(receivers=self.N, D=int(len(D)), D_on_mover=int(movmask[obj].sum()), D_touched_prev=int(len(t_prev)),
                 D_touched_cur=int(len(t_cur)), records_prev=int(len(prev["ri"])), records_rediscovered=int(len(rD["ri"])))
        S = {}
        keep = ~np.isin(prev["ri"], D)
        ri = np.concatenate([prev["ri"][keep], D[rD["ri"].cpu().numpy()]])
        node = np.concatenate([prev["node"][keep], rD["node"].cpu().numpy()])
        unres = np.concatenate([prev["unres"][keep], rD["unresolved"].cpu().numpy()])
        o = np.argsort(ri * (cs.H.M + 1) + node, kind="stable")
        S["ri"], S["node"], S["unres"] = ri[o], node[o], unres[o]
        tk = ~np.isin(prev["touched"][:, 0], D)
        S["touched"] = np.concatenate([prev["touched"][tk], np.stack([rD["touched"].cpu().numpy(), rD["touched_obj"].cpu().numpy()], 1)])
        S["c"] = prev["c"].copy(); S["c"][D] = cD
        del rD, fpD
        # ---- R3 and R4 pass 1
        t0 = tic()
        S["cnt3"] = prev["cnt3"].copy(); S["cnt3"][D] = G.apportion(self.budget, cD)
        S["cnt1"] = prev["cnt1"].copy(); S["cnt1"][D] = G.apportion(self.budget // 2, cD)
        D3 = D[(S["cnt3"][D] != prev["cnt3"][D]).any(1)]
        D1 = D[(S["cnt1"][D] != prev["cnt1"][D]).any(1)]
        n3 = G.stratified_rays(S["cnt3"][D3], D3, self.seed, 3)
        n1 = G.stratified_rays(S["cnt1"][D1], D1, self.seed, 41, 0.5)
        T["raygen_r3_p1"] = tic() - t0; t0 = tic()
        S["r3"], A["r3"] = self.splice(prev["r3"], D3, n3, movmask, boxes)
        S["p1"], A["p1"] = self.splice(prev["p1"], D1, n1, movmask, boxes)
        T["legit_trace_r3_p1"] = tic() - t0
        A["D3_regenerated"] = int(len(D3)); A["D1_regenerated"] = int(len(D1))
        # ---- R4 pass 2 for D and receivers with a retraced pass-1 ray
        t0 = tic()
        Tr = np.unique(np.concatenate([D, A["p1"].pop("_retraced_receivers")]))
        A["r3"].pop("_retraced_receivers")
        if not len(Tr):
            S["ndef"] = prev["ndef"].copy(); S["tech"] = prev["tech"]
            S["p2"], A["p2"] = self.splice(prev["p2"], Tr, empty_rays(), movmask, boxes)
            A["p2"].pop("_retraced_receivers"); A["T_pass2_receivers"] = 0
            T["r4_pass2_plan"] = 0.0; T["legit_trace_p2"] = tic() - t0
            S["timing"] = T
            return S, A
        m = np.isin(S["ri"], Tr)
        rT = self.recs_torch(S["ri"][m], S["node"][m], S["unres"][m])
        rT["ri"] = torch.as_tensor(np.searchsorted(Tr, S["ri"][m]), device=dev)
        fpT = G.footprints(cs.px, cs.nodes, rT, dev)
        pm = np.isin(S["p1"]["pid"], Tr)
        p1T = {k: S["p1"][k][pm] for k in ("pid", "b", "u0", "u1", "u2", "u3")}
        t1T = {k: S["p1"][k][pm] for k in ("hit", "t")}
        p2T, techT, ndefT, _ = G.r4_pass2(Tr, rT, fpT, cs.H, S["c"][Tr], p1T, t1T, self.seed, self.budget, self.tmax, dev)
        del rT, fpT
        T["r4_pass2_plan"] = tic() - t0; t0 = tic()
        S["ndef"] = prev["ndef"].copy(); S["ndef"][Tr] = ndefT
        S["tech"] = splice_tech(prev["tech"], Tr, tech_global(techT, Tr))
        S["p2"], A["p2"] = self.splice(prev["p2"], Tr, p2T, movmask, boxes)
        A["p2"].pop("_retraced_receivers")
        T["legit_trace_p2"] = tic() - t0
        A["T_pass2_receivers"] = int(len(Tr))
        torch.cuda.empty_cache()
        S["timing"] = T
        return S, A

    def splice(self, prev, regen, new_r, movmask, boxes):
        """Stored rays of receivers outside `regen` are kept; rays of `regen` are the newly generated ones (same canonical
        ids). A kept or regenerated ray keeps its stored trace iff the stored ray has the same id and offsets and the
        legitimate rule does not invalidate it; everything else is retraced."""
        obj = self.cs.px.obj
        inreg = np.isin(prev["pid"], regen)
        keep = {k: v[~inreg] for k, v in prev.items()}
        sub = {k: v[inreg] for k, v in prev.items()}
        nk = rkey(new_r["ident"])
        new = {k: new_r[k] for k in RAY_FIELDS}
        new["key"] = nk
        if len(sub["key"]):
            pos = np.minimum(np.searchsorted(sub["key"], nk), len(sub["key"]) - 1)
            match = sub["key"][pos] == nk
            for k in ("b", "u0", "u1", "u2", "u3"):
                match &= sub[k][pos] == new_r[k]
        else:
            pos = np.zeros(len(nk), np.int64); match = np.zeros(len(nk), bool)
        for k in ALL_TRACE:
            new[k] = sub[k][pos] if len(sub["key"]) else np.zeros((len(nk),) + prev[k].shape[1:], prev[k].dtype)
        allr = {k: np.concatenate([keep[k], new[k]]) for k in keep}
        stored = np.concatenate([np.ones(len(keep["key"]), bool), match])
        hit = allr["hit"].astype(np.int64)
        inv = movmask[obj[allr["pid"]]] | ((hit >= 0) & movmask[obj[np.maximum(hit, 0)]]) | ((allr["flags"] & 4) > 0)
        seg = allr["seg"].astype(np.float64)
        for lo, hi in boxes:
            inv |= MG.seg_box(seg[:, :3], seg[:, 3:], lo, hi)
        retr = ~stored | inv
        idx = np.flatnonzero(retr)
        ch = np.zeros(0, bool)
        if len(idx):
            hit_old = allr["hit"][idx].astype(np.int64); hb_old = allr["hbin"][idx].copy()
            tr = self.trace({k: allr[k][idx] for k in ("pid", "b", "u0", "u1", "u2", "u3")})
            for k in ALL_TRACE:
                allr[k][idx] = tr[k]
            hn = allr["hit"][idx].astype(np.int64)
            ch = ((hit_old != hn) | ((hb_old != allr["hbin"][idx]) & (hn >= 0))) & stored[idx]
        rrecv = np.unique(allr["pid"][idx])
        o = np.argsort(allr["key"], kind="stable")
        allr = {k: v[o] for k, v in allr.items()}
        acc = dict(rays=int(len(retr)), regenerated=int(len(nk)), regenerated_with_stored=int(match.sum()),
                   invalidated_stored=int((stored & inv).sum()), retraced=int(len(idx)),
                   retraced_frac=float(len(idx) / max(len(retr), 1)),
                   retraced_and_changed_vs_stored=int(ch.sum()), _retraced_receivers=rrecv)
        return allr, acc


def canonical_trace(t):
    """Amendment 1 item 2: persistent trace fields + raw diagnostic fields of one B1-Q trace (see MISS_HBIN)."""
    hit = np.asarray(t["hit"]); hb = np.asarray(t["hbin"]); fl = np.asarray(t["flags"])
    out = dict(hit=hit, hbin=np.where(hit < 0, np.uint8(MISS_HBIN), hb).astype(hb.dtype), t=t["t"],
               flags=(fl & STATE_FLAG_MASK).astype(fl.dtype), seg=t["seg"],
               raw_hbin=hb, diag_bit1=((fl >> 1) & 1).astype(np.uint8))
    return out


def empty_rays():
    z = np.zeros(0, np.float32)
    return dict(pid=np.zeros(0, np.int64), b=np.zeros(0, np.int64), u0=z, u1=z, u2=z, u3=z, w=np.zeros(0),
                ident=np.zeros((0, 4), np.int64))


def tech_global(tech, R):
    out = {k: np.asarray(v) for k, v in tech.items()}
    out["recv"] = np.asarray(R, np.int64)[out["ri"]] if len(out["ri"]) else np.zeros(0, np.int64)
    return out


def splice_tech(prev, Tr, newt):
    keep = ~np.isin(prev["recv"], Tr)
    out = {k: np.concatenate([prev[k][keep], newt[k]]) for k in ("recv", "z0", "z1", "p0", "pw", "n", "tid", "state")}
    o = np.argsort(out["recv"], kind="stable")
    return {k: v[o] for k, v in out.items()}


def eq_count(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return -1
    if a.dtype.kind == "f":
        a = a.view(np.uint64 if a.dtype.itemsize == 8 else np.uint32); b = b.view(a.dtype)
    d = a != b
    return int(d.reshape(len(d), -1).any(1).sum()) if a.ndim else int(d)


def compare(S, F):
    out = {}
    for k in ("ri", "node", "unres", "c", "cnt3", "cnt1", "ndef"):
        out[k] = eq_count(S[k], F[k])
    ts = S["touched"][np.lexsort((S["touched"][:, 1], S["touched"][:, 0]))]
    tf = F["touched"][np.lexsort((F["touched"][:, 1], F["touched"][:, 0]))]
    out["touched"] = eq_count(ts, tf)
    tsr = {k: S["tech"][k] for k in S["tech"] if k != "ri"}
    tfr = {k: F["tech"][k] for k in F["tech"] if k != "ri"}
    out["tech"] = {k: eq_count(tsr[k], tfr[k]) for k in tsr}
    for part in ("r3", "p1", "p2"):
        out[part] = {k: eq_count(S[part][k], F[part][k]) for k in F[part] if k not in DIAG_FIELDS}
    flat = [v for v in out.values() if not isinstance(v, dict)] + [x for v in out.values() if isinstance(v, dict) for x in v.values()]
    out["exact"] = bool(all(x == 0 for x in flat))
    # Amendment 1 item 2: raw diagnostic differences, reported separately (not part of 'exact')
    raw = {}
    for part in ("r3", "p1", "p2"):
        miss = F[part]["hit"] < 0
        raw[part] = dict(raw_hbin=eq_count(S[part]["raw_hbin"], F[part]["raw_hbin"]),
                         raw_hbin_on_miss=int((miss & (S[part]["raw_hbin"] != F[part]["raw_hbin"])).sum()),
                         raw_hbin_on_hit=int((~miss & (S[part]["raw_hbin"] != F[part]["raw_hbin"])).sum()),
                         diag_bit1=eq_count(S[part]["diag_bit1"], F[part]["diag_bit1"]))
    out["raw_diagnostic"] = raw
    return out


def state_hash(S):
    h = hashlib.sha256()
    for k in ("ri", "node", "unres", "c", "cnt3", "cnt1", "ndef"):
        h.update(np.ascontiguousarray(S[k]).tobytes())
    for part in ("r3", "p1", "p2"):
        for k in sorted(S[part]):
            if k not in DIAG_FIELDS:
                h.update(np.ascontiguousarray(S[part][k]).tobytes())
    return h.hexdigest()


def is_identity(poses):
    return all(np.array_equal(R, np.eye(3)) and not np.any(t) for R, t in poses)


def changed_vs(prev, cur):
    """Rays whose trace differs from the previous pose's (WL129 'changed': hit differs, or bin differs on a hit)."""
    out = {}
    for part in ("r3", "p1", "p2"):
        a, b = prev[part], cur[part]
        common, ia, ib = np.intersect1d(a["key"], b["key"], assume_unique=True, return_indices=True)
        ha, hb = a["hit"][ia].astype(np.int64), b["hit"][ib].astype(np.int64)
        ch = (ha != hb) | ((a["hbin"][ia] != b["hbin"][ib]) & (ha >= 0))
        out[part] = dict(common=int(len(common)), changed=int(ch.sum()), new_ids=int(len(b["key"]) - len(common)),
                         dropped_ids=int(len(a["key"]) - len(common)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget", type=int, default=512); ap.add_argument("--tmax", type=int, default=64)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--edits", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = Life(a.case, a.cap, a.seed, a.budget, a.tmax)
    st, cs = L.cs.st, L.cs
    objs, poses0 = st["objs"], st["poses0"]
    head = dict(case=a.case, N=L.N, seed=a.seed, budget=a.budget, tmax=a.tmax, cap=a.cap, pad_m=PAD, device=EB.device(),
                build_s=cs.t_build,
                persistent_state=dict(amendment="gr131_amendment1 item 2", miss_hbin=MISS_HBIN, state_flag_mask=STATE_FLAG_MASK,
                                      diag_fields=list(DIAG_FIELDS)))
    t0 = tic(); F0 = L.fresh(); head["T0_fresh_s"] = tic() - t0
    F0b = L.fresh()
    head["T0_repeat_equal"] = compare(F0b, F0)["exact"]
    head["T0_hash"] = state_hash(F0)
    head["T0_stats"] = F0["stats"]
    head["T0_rays"] = {p: int(len(F0[p]["key"])) for p in ("r3", "p1", "p2")}
    head["T0_timing"] = F0["timing"]
    del F0b
    (out / f"life_{a.case}_head.json").write_text(json.dumps(head, indent=1, default=float))
    print(json.dumps({k: head[k] for k in ("case", "N", "T0_repeat_equal", "T0_rays")}), flush=True)
    for ed in edits_for(a.case):
        if a.edits and ed["id"] not in a.edits:
            continue
        fo = out / f"life_{a.case}_{ed['id']}.json"
        if fo.exists():
            continue
        ids = MG.resolve_movers(objs, ed["movers"])
        EB.set_pose(st, poses0); cs.refresh()
        poses = poses0
        chain = F0
        prevF = F0
        rep = dict(id=ed["id"], movers=[objs[k].sid for k in ids], steps=[])
        for si, step in enumerate(ed["steps"]):
            prev_poses = poses
            poses = MG.compose(poses, ids, step, objs)
            sr = dict(step=si, op={k: v for k, v in step.items() if k != "moduleE"})
            t0 = tic(); EB.set_pose(st, poses); cs.refresh(); sr["carrier_update_s"] = tic() - t0
            boxes = [MG.aabb(objs, ids, prev_poses, PAD), MG.aabb(objs, ids, poses, PAD)]
            t0 = tic(); Fc = L.fresh(); sr["fresh_s"] = tic() - t0
            t0 = tic(); Sc, acc = L.selective(chain, ids, boxes); sr["selective_s"] = tic() - t0
            sr["fresh_timing"] = Fc["timing"]; sr["selective_timing"] = Sc["timing"]
            sr["accounting"] = acc
            sr["selective_vs_fresh"] = compare(Sc, Fc)
            sr["changed_vs_prev_fresh"] = changed_vs(prevF, Fc)
            sr["records_fresh"] = int(len(Fc["ri"]))
            sr["pose_is_identity"] = is_identity(poses)
            if is_identity(poses):
                sr["return_to_T0_selective"] = compare(Sc, F0)
                sr["return_to_T0_fresh"] = compare(Fc, F0)
            sr["gpu_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
            rep["steps"].append(sr)
            print(json.dumps(dict(edit=ed["id"], step=si, exact=sr["selective_vs_fresh"]["exact"], D=acc["D"],
                                  retraced={p: acc[p]["retraced_frac"] for p in ("r3", "p1", "p2")},
                                  fresh_s=round(sr["fresh_s"], 2), selective_s=round(sr["selective_s"], 2))), flush=True)
            chain, prevF = Sc, Fc
        EB.set_pose(st, poses0); cs.refresh()
        fo.write_text(json.dumps(rep, indent=1, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
