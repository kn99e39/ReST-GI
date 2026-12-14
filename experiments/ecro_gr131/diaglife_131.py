"""WL131 Amendment 1 qualification diagnostic (read-only): attribute selective != fresh lifecycle mismatches on one case.
Replays lifecycle131.main for the given edits (same order, seed and arguments) and, at every step whose selective state
differs from the fresh rebuild, dumps per part the differing rays: field, receiver / hit patch / their objects, whether the
selective value equals the T0 fresh value (stored ray kept), the fresh value at the previous step, and the CSA flag bits on
both sides.
python diaglife_131.py OUT.json CASE --seed S --edits ID ... [--replay-before ID ...]"""
import envb1_131 as EB  # noqa: F401  (must be first)
import argparse
import json

import numpy as np

import lifecycle131 as LC

MG = EB.MG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("case")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--edits", nargs="+", required=True)
    ap.add_argument("--replay-before", nargs="*", default=[])
    a = ap.parse_args()
    L = LC.Life(a.case, 1024, a.seed, 512, 64)
    st, cs = L.cs.st, L.cs
    objs, poses0 = st["objs"], st["poses0"]
    F0 = L.fresh()
    tab = st["tab"]
    pobj = np.asarray(tab.POBJ, np.int64)
    res = dict(case=a.case, seed=a.seed, edits={})
    order = [e for e in LC.edits_for(a.case) if e["id"] in set(a.edits) | set(a.replay_before)]
    for ed in order:
        ids = MG.resolve_movers(objs, ed["movers"])
        EB.set_pose(st, poses0); cs.refresh()
        poses = poses0; chain = F0; prevF = F0
        rows = []
        for si, step in enumerate(ed["steps"]):
            prev_poses = poses
            poses = MG.compose(poses, ids, step, objs)
            EB.set_pose(st, poses); cs.refresh()
            boxes = [MG.aabb(objs, ids, prev_poses, LC.PAD), MG.aabb(objs, ids, poses, LC.PAD)]
            Fc = L.fresh()
            Sc, acc = L.selective(chain, ids, boxes)
            cmp = LC.compare(Sc, Fc)
            row = dict(step=si, exact=cmp["exact"], parts={})
            if ed["id"] in a.edits and not cmp["exact"]:
                for part in ("r3", "p1", "p2"):
                    S, Fr, P0, Pp = Sc[part], Fc[part], F0[part], prevF[part]
                    assert np.array_equal(S["key"], Fr["key"])
                    i0 = np.searchsorted(P0["key"], S["key"]); i0 = np.clip(i0, 0, len(P0["key"]) - 1)
                    in0 = P0["key"][i0] == S["key"]
                    ip = np.clip(np.searchsorted(Pp["key"], S["key"]), 0, len(Pp["key"]) - 1)
                    inp = Pp["key"][ip] == S["key"]
                    pr = {}
                    for f in ("hbin", "flags"):
                        d = np.flatnonzero(S[f] != Fr[f])
                        if not len(d):
                            continue
                        hit = S["hit"][d].astype(np.int64)
                        sel_eq_T0 = in0[d] & (S[f][d] == P0[f][i0[d]])
                        fr_eq_T0 = in0[d] & (Fr[f][d] == P0[f][i0[d]])
                        sel_eq_prev = inp[d] & (S[f][d] == Pp[f][ip[d]])
                        fr_eq_prev = inp[d] & (Fr[f][d] == Pp[f][ip[d]])
                        mov = np.isin(pobj, ids)
                        ent = dict(n=int(len(d)), sel_equals_T0=int(sel_eq_T0.sum()), fresh_equals_T0=int(fr_eq_T0.sum()),
                                   sel_equals_prev_fresh=int(sel_eq_prev.sum()), fresh_equals_prev_fresh=int(fr_eq_prev.sum()),
                                   hit_on_mover=int(mov[np.maximum(hit, 0)].sum()), recv_on_mover=int(mov[S["pid"][d]].sum()),
                                   hit_objects=dict(zip(*[x.tolist() for x in np.unique(pobj[np.maximum(hit, 0)], return_counts=True)])),
                                   recv_objects=dict(zip(*[x.tolist() for x in np.unique(pobj[S["pid"][d]], return_counts=True)])),
                                   distinct_hit_patches=int(len(np.unique(hit))))
                        if f == "flags":
                            x = S[f][d].astype(np.int64) ^ Fr[f][d].astype(np.int64)
                            ent["xor_bits"] = {str(b): int(((x >> b) & 1).sum()) for b in range(4)}
                            ent["sel_flags"] = dict(zip(*[v.tolist() for v in np.unique(S[f][d], return_counts=True)]))
                            ent["fresh_flags"] = dict(zip(*[v.tolist() for v in np.unique(Fr[f][d], return_counts=True)]))
                        else:
                            ent["examples"] = [dict(pid=int(S["pid"][j]), hit=int(S["hit"][j]), sel=int(S[f][j]), fresh=int(Fr[f][j]),
                                                    T0=int(P0[f][i0[j]]) if in0[j] else None) for j in d[:12]]
                        pr[f] = ent
                    row["parts"][part] = pr
            rows.append(row)
            chain, prevF = Sc, Fc
        EB.set_pose(st, poses0); cs.refresh()
        res["edits"][ed["id"]] = rows
        print(ed["id"], json.dumps(rows)[:3000], flush=True)
    open(a.out, "w").write(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


if __name__ == "__main__":
    main()
