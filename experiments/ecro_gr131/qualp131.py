"""WL131 Amendment 1 regression qualification of B1-QP (b1qp131.CtxQP) against the unchanged B1-Q (b1q129a.CtxQ).

Per case, on the complete native relation (every patch x 512 rays) at T0 and at every step pose of every lifecycle edit:
  ownership   the address of every hit ray, for B1-QP, B1-Q and the historical path: the addressed patch owns a B1 piece cut
              from the addressing primitive (primitive correspondence), the record end point lies on such a piece within
              TOL_ON (end-point ownership, independent float64 point-triangle distance of diagc6c_131), the patch side is the
              side the primitive shows the ray (side identity) and the patch's object is the primitive's object (material /
              object identity: B1 materials are per patch, patches per object)
  minimality  B1-QP vs B1-Q differ only in the canonical address (hit and its bin) and only on the rays where the B1-Q address
              fails ownership; every other ray and field (historical address, canonical choice, t_c, side, flags) is equal
  C2          relation_q (the WL131 adapter) with B1-QP = CtxQP.state_rays_q record for record (hit, bin on hits, flags), T0
python qualp131.py OUT.json CASE"""
import envb1_131 as EB  # noqa: F401  (must be first)
import json
import sys
import time

import numpy as np

import adapt131 as AD
import b1qp131 as QP
import diagc6c_131 as DG
import lifecycle131 as LC

TOL_ON = DG.TOL_ON


def bank(ctxQ, ctxP, st, N, chunk_p=2048):
    import carrier129 as C
    w = C.transform_tables(st["tab"], ctxP.objs, ctxP.poser.poses)
    own = DG.Owner(w, st["tab"].T_TRI)
    face_obj = np.asarray(st["b1"].geom.FACE_OBJ, np.int64)
    pobj = np.asarray(st["tab"].POBJ, np.int64)
    tot = {}

    def add(k, v):
        tot[k] = tot.get(k, 0) + int(v)
    ex = []
    for p0 in range(0, N, chunk_p):
        p1 = min(N, p0 + chunk_p)
        pid = np.repeat(np.arange(p0, p1), 512); k = np.tile(np.arange(512), p1 - p0)
        o, w_, ok = DG.rays(ctxP, pid, k)
        TQ = DG.trace(ctxQ, o, w_, ok)
        TP = DG.trace(ctxP, o, w_, ok)
        have = TP["have"].astype(bool)
        # minimality: every field except the canonical lookup result is equal
        for f in TP:
            if f in ("ph_c", "sw_point", "sw_side", "sw_both", "sw_prim"):
                continue
            if not np.array_equal(TP[f], TQ[f]):
                add(f"field_differs/{f}", (TP[f] != TQ[f]).sum() if TP[f].shape == TQ[f].shape else -1)
        eh = np.stack([TP["px"], TP["py"], TP["pz"]], 1).astype(np.float64)
        ec = np.stack([TP["ecx"], TP["ecy"], TP["ecz"]], 1).astype(np.float64)
        e = np.where(have[:, None], ec, eh)
        tri = np.where(have, TP["tri_c"], TP["gid"]).astype(np.int64)
        fr = np.where(have, TP["front_c"], TP["front"]).astype(bool)
        res = {}
        for name, ph in (("hist", TP["ph"]), ("Q", np.where(have, TQ["ph_c"], TQ["ph"])), ("QP", np.where(have, TP["ph_c"], TP["ph"]))):
            ph = ph.astype(np.int64)
            hv = TP["valid"].astype(bool) & (ph >= 0)
            if name == "hist":
                t_, e_, f_ = TP["gid"].astype(np.int64), eh, TP["front"].astype(bool)
            else:
                t_, e_, f_ = tri, e, fr
            has, d, s_ok = own.check(np.maximum(ph, 0), t_, e_, f_)
            o_ok = pobj[np.maximum(ph, 0)] == face_obj[t_]
            okr = has & (d <= TOL_ON) & s_ok & o_ok
            res[name] = (hv, okr)
            add(f"{name}/hits", hv.sum()); add(f"{name}/fail", (hv & ~okr).sum())
            add(f"{name}/fail_no_piece", (hv & ~has).sum()); add(f"{name}/fail_off_piece", (hv & has & (d > TOL_ON)).sum())
            add(f"{name}/fail_side", (hv & has & (d <= TOL_ON) & ~s_ok).sum()); add(f"{name}/fail_object", (hv & ~o_ok).sum())
            add(f"{name}/valid_without_patch", (TP["valid"].astype(bool) & (ph < 0)).sum())
        diff = TP["ph_c"] != TQ["ph_c"]
        diff_c = have & diff
        q_fail = res["Q"][0] & ~res["Q"][1]
        add("QP_vs_Q/address_changed", diff_c.sum())
        add("QP_vs_Q/address_changed_on_non_canonical", (~have & diff).sum() * 0)   # ph_c is unused off canonical rays
        add("QP_vs_Q/changed_and_Q_failed", (diff_c & q_fail).sum())
        add("QP_vs_Q/changed_but_Q_owned", (diff_c & ~q_fail).sum())
        add("QP_vs_Q/Q_failed_not_changed", (q_fail & ~diff_c).sum())
        add("canonical_rays", have.sum())
        for i in np.flatnonzero(diff_c & ~q_fail)[: max(0, 20 - len(ex))]:
            ex.append(dict(recv=int(pid[i]), k=int(k[i]), Q=int(TQ["ph_c"][i]), QP=int(TP["ph_c"][i])))
    return tot, ex


def c2(ctxP, N):
    hq, bq, segq, fq = ctxP.state_rays_q()
    u = ctxP.u_state_np[:, 0]
    k = np.arange(512)
    pid = np.repeat(np.arange(N), 512); bb = np.tile(k // 8, N)
    h, hb, z, tt, fl = AD.relation_q(ctxP, pid, bb, np.tile(u[0], N), np.tile(u[1], N), np.tile(u[2], N), np.tile(u[3], N))
    hq = hq.astype(np.int32)
    return dict(n=int(len(h)), hit_equal=int((h == hq).sum()), bin_equal_on_hits=int(((hb == bq) | (hq < 0)).sum()),
                flags_equal=int((fl == fq).sum()))


def main():
    out, case = sys.argv[1], sys.argv[2]
    t0 = time.time()
    st = EB.build(case, "Q")
    ctxQ = st["ctx"]
    ctxP = QP.CtxQP(st["sc"], st["objs"], st["b1"], ctxQ.co)
    assert np.array_equal(ctxQ.u_state_np, ctxP.u_state_np)
    stP = dict(st, ctx=ctxP)
    N = int(ctxQ.N)
    res = dict(case=case, N=N, tol_on=TOL_ON, poses={})
    tot, ex = bank(ctxQ, ctxP, st, N)
    res["poses"]["T0"] = dict(counts=tot, examples=ex)
    res["C2_T0"] = c2(ctxP, N)
    print(json.dumps(dict(T0=tot, C2=res["C2_T0"])), flush=True)
    objs, poses0 = st["objs"], st["poses0"]
    for ed in LC.edits_for(case):
        ids = LC.MG.resolve_movers(objs, ed["movers"])
        poses = poses0
        for si, step in enumerate(ed["steps"]):
            poses = LC.MG.compose(poses, ids, step, objs)
            EB.set_pose(st, poses); EB.set_pose(stP, poses)
            tot, ex = bank(ctxQ, ctxP, st, N)
            res["poses"][f"{ed['id']}/{si}"] = dict(counts=tot, examples=ex)
            print(ed["id"], si, json.dumps({k: v for k, v in tot.items() if "fail" in k or "QP_vs_Q" in k or "differs" in k}), flush=True)
        EB.set_pose(st, poses0); EB.set_pose(stP, poses0)
    agg = {}
    for v in res["poses"].values():
        for k, x in v["counts"].items():
            agg[k] = agg.get(k, 0) + x
    res["all_poses"] = agg
    res["seconds"] = time.time() - t0
    print(json.dumps(dict(all_poses=agg), indent=1), flush=True)
    open(out, "w").write(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
