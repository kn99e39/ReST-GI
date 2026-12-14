"""WL131 Task C: physical effects of the B1-Q coincident-surface attribution (CSA) on the WL131 arms (B1-Q cases).

For the same rays, the B1-Q address (adapt131.relation_q = CtxQ.state_rays_q receiver statements) is compared with the
historical B1 address (patch_of on the reported primitive, Ctx129 kind B1 statements, returned by relation_q(hist=True)).
Per arm (R0 native, R1 'SA', R3, R4 at 512 rays; seeds given) and for the dense reference rays:
  classes   miss -> hit (historical -1, B1-Q a patch), hit -> miss, patch change on the same object, change of object
            (material-boundary proxy: one BSDF per object in these scenes), optical-side change (PSIDE of the two
            patches differs), bin-only change; near-coincident share (flag bit 0), residual (bit 2), tie (bit 3)
  effect    E1 (physical / diffuse fields) with B1-Q vs historical addressing: relative L1 and signed difference, for
            the arm and for the dense reference; and whether the arm-vs-dense total L1 ordering changes.
python csa131.py CASE OUT_DIR --seeds S... [--n-eval 1024 --kappa-dense 512]
"""
import envb1_131 as EB  # noqa: F401  (must be first)
import argparse
import json
import time
from pathlib import Path

import numpy as np

import adapt131 as AD
import eval_b1_131 as V
import gr131 as G


def trace_both(case, r):
    h, hb, z, t, fl, hs = AD.relation_q(case.ctx, r["pid"], r["b"], r["u0"], r["u1"], r["u2"], r["u3"], hist=True)
    return dict(hit=h, hbin=hb, flags=fl, z=z), dict(hit=hs["hist_hit"].astype(np.int32), hbin=hs["hist_bin"].astype(np.uint8)), hs


def classes(tab, q, h):
    qh, hh = q["hit"].astype(np.int64), h["hit"].astype(np.int64)
    n = len(qh)
    m2h = (hh < 0) & (qh >= 0)
    h2m = (hh >= 0) & (qh < 0)
    both = (hh >= 0) & (qh >= 0)
    diff = both & (qh != hh)
    objq, objh = tab.POBJ[np.maximum(qh, 0)], tab.POBJ[np.maximum(hh, 0)]
    sq, sh = tab.PSIDE[np.maximum(qh, 0)], tab.PSIDE[np.maximum(hh, 0)]
    fl = q["flags"]
    return dict(rays=int(n), miss_to_hit=int(m2h.sum()), hit_to_miss=int(h2m.sum()),
                patch_change_same_object=int((diff & (objq == objh)).sum()), object_change=int((diff & (objq != objh)).sum()),
                optical_side_change=int((diff & (sq != sh)).sum()), bin_only_change=int((both & ~diff & (q["hbin"] != h["hbin"])).sum()),
                near_coincident=int(((fl & 1) > 0).sum()), canon_differs=int(((fl & 2) > 0).sum()),
                residual=int(((fl & 4) > 0).sum()), tie=int(((fl & 8) > 0).sum()),
                any_change_frac=float((m2h | h2m | diff | (both & (q["hbin"] != h["hbin"]))).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n-eval", type=int, default=1024); ap.add_argument("--kappa-dense", type=int, default=512)
    ap.add_argument("--cap", type=int, default=1024); ap.add_argument("--tmax", type=int, default=64)
    ap.add_argument("--table-seed", type=int, default=131410); ap.add_argument("--dense-seed", type=int, default=131710)
    ap.add_argument("--eval-seed", type=int, default=131600)
    ap.add_argument("--pose", nargs=2, default=None, metavar=("EDIT", "STEP"),
                    help="evaluate at the pose after STEP (0-based) of the WL129 / WL129A edit EDIT")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    js = a.out / (f"csa_{a.case}.json" if a.pose is None else f"csa_{a.case}_{a.pose[0]}_{a.pose[1]}.json")
    if js.exists():
        print("exists", js); return
    t_all = time.perf_counter()
    ci = V.CASE_INDEX[a.case]
    case = V.B1Case(a.case, a.cap, a.n_eval, a.eval_seed)
    R, N, tab = case.recv, case.N, case.st["tab"]
    pose_rep = None
    if a.pose is not None:
        import lifecycle131 as LC
        st = case.st
        ed = [e for e in LC.edits_for(a.case) if e["id"] == a.pose[0]][0]
        ids = EB.MG.resolve_movers(st["objs"], ed["movers"])
        poses = st["poses0"]
        for step in ed["steps"][:int(a.pose[1]) + 1]:
            poses = EB.MG.compose(poses, ids, step, st["objs"])
        pairs = EB.set_pose(st, poses)
        case.refresh()
        pose_rep = dict(edit=a.pose[0], step=int(a.pose[1]), movers=[st["objs"][k].sid for k in ids], coincident_pairs=int(len(pairs)))
    tabs = case.tables(512, a.table_seed + 1000 * ci)
    fields = ("physical", "diffuse")
    res = dict(case=a.case, env=EB.device(), n_eval=len(R), arms={}, pose=pose_rep)
    # dense rays (hashed iid, as eval_b1_131.DenseB1), both addressings
    K = a.kappa_dense
    pid = np.repeat(R, G.NB * K); b = np.tile(np.repeat(np.arange(G.NB), K), len(R)); j = np.tile(np.arange(K), len(R) * G.NB)
    seed_d = a.dense_seed + 1000 * ci
    u = [G.hash_u01(seed_d, pid, b, j, d) for d in range(4)]
    rd = dict(pid=pid, b=b, u0=u[0], u1=u[1], u2=u[2], u3=u[3], w=((b // G.NPHI) + u[2].astype(np.float64)) / G.NZ * G.DOMEGA / K)
    qd, hd, _ = trace_both(case, rd)
    Dq = {f: V.e1_and_keys(R, rd, qd, tabs[f], N)[0] for f in fields}
    Dh = {f: V.e1_and_keys(R, rd, hd, tabs[f], N)[0] for f in fields}
    res["dense"] = dict(classes=classes(tab, qd, hd), **{f"E1_{f}_rel_l1_Q_vs_H": float(np.abs(Dq[f] - Dh[f]).sum() / np.abs(Dq[f]).sum())
                                                       for f in fields},
                        **{f"E1_{f}_signed_Q_minus_H": float((Dq[f] - Dh[f]).sum() / Dq[f].sum()) for f in fields})
    del rd, qd, hd, pid, b, j, u
    recs, fp = case.discover(R)
    for s in a.seeds:
        arms = dict(R0=V.arm_native(case.ctx, R), R1_SA=V.arm_rcontrol(N, R, "SA", s + 7 * 512, 8))
        arms["R3"], _ = V.arm_r3(R, recs, fp, s, case.dev, 512)
        arms["R4"], _, _ = V.arm_r4(case, R, recs, fp, s, 512, a.tmax)
        for name, r in arms.items():
            if name == "R0" and s != a.seeds[0]:
                continue
            q, h, _ = trace_both(case, r)
            ent = dict(classes=classes(tab, q, h))
            for f in fields:
                Eq, _, _ = V.e1_and_keys(R, r, q, tabs[f], N)
                Eh, _, _ = V.e1_and_keys(R, r, h, tabs[f], N)
                ent[f] = dict(rel_l1_Q_vs_H=float(np.abs(Eq - Eh).sum() / np.abs(Eq).sum()),
                              signed_Q_minus_H=float((Eq - Eh).sum() / Eq.sum()),
                              total_l1_vs_dense_Q=float(np.abs(Eq - Dq[f]).sum() / np.abs(Dq[f]).sum()),
                              total_l1_vs_dense_H=float(np.abs(Eh - Dh[f]).sum() / np.abs(Dh[f]).sum()))
            res["arms"][f"{name}_s{s}" if name != "R0" else "R0"] = ent
        print("seed", s, round(time.perf_counter() - t_all, 1), flush=True)
    res["seconds"] = time.perf_counter() - t_all
    js.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["dense"]), flush=True)


if __name__ == "__main__":
    main()
