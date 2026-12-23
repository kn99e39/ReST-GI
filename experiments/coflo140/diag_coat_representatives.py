"""WL140 development diagnostic (no result of the batch): why the composed n3p band of the WL139 coat fixtures is lower
on LabServer69 than in the frozen Phase D run (requalification, base revision; bands n1 and n2 and the physical
state probes agree).

The coat operators of Phase D are compiled at run time from `per_group` = 2 representative surface points per group,
chosen by `torch.randperm` on a CUDA generator (experiments/coflo139/scenes_b.representatives). This script measures,
for every patch centre of every group, what the physical response at that point returns (hit shape, share of valid
samples, mean sample weight = an albedo estimate over cosine-distributed incident directions), and names the
representatives chosen on this machine.

    python diag_coat_representatives.py <tree with experiments/coflo139> <fixture view> <out json>
"""

import json
import sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(tree), str(tree / "experiments/coflo139")]
import numpy as np      # noqa: E402
import torch            # noqa: E402
import phase_d as D     # noqa: E402  (sets the Mitsuba variant, reads the frozen protocol; nothing is written)

mi, dr = D.mi, D.dr
from coflo.physical.interop import to_dr3                    # noqa: E402
from coflo.physical.response_sampling import point_response  # noqa: E402


def main():
    view, dest = sys.argv[2], Path(sys.argv[3])
    family = view.split(":")[0]
    comp = D.components(family)
    seed = D.P["seeds"]["coflo"]
    cfg = D.Config(view, comp, {}, seed)
    fx, car, gs = cfg.fx, cfg.car, cfg.gs
    ocfg = D.P["operators"]["coat"]
    reps = D.scenes_b.representatives(car, gs, per_group=ocfg["per_group"], seed=ocfg["representatives_seed"])
    g = torch.Generator(device="cuda").manual_seed(3)
    report = dict(view=view, torch=torch.__version__, device=torch.cuda.get_device_name(0), patches=int(car.NP),
                  specs=[s.shape_id for s in fx.specs],
                  randperm_fingerprint=torch.randperm(40, generator=g, device="cuda").tolist(),
                  chosen={str(k): [dict(patch=p, q=q, scale=sc) for p, q, sc in v] for k, v in reps.items()}, groups={})
    patch = torch.arange(car.NP, device="cuda")
    q = torch.full((car.NP, 4), .5, dtype=torch.float64, device="cuda")
    group, scale = gs(patch, q)
    # cosine-distributed incident directions in the local frame (rows t, b, n), one fixed set
    rs = np.random.default_rng(7)
    u = rs.random((4096, 2))
    r, phi = np.sqrt(u[:, 0]), 2 * np.pi * u[:, 1]
    wi = torch.tensor(np.stack((r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u[:, 0])), 1), dtype=torch.float64, device="cuda")
    chosen = {gid: {p for p, _, _ in v} for gid, v in reps.items()}
    for gid in torch.unique(group).tolist():
        if gid < 0:
            continue
        idx = torch.nonzero(group == gid)[:, 0].tolist()
        rows = []
        for i in idx:
            pt = torch.as_tensor([i], device="cuda")
            p, n, _ = car.rays(pt, torch.zeros(1, dtype=torch.long, device="cuda"), q[i:i + 1])
            try:
                _, _, _, t, b, nn = car.locate(car.patch_surface[pt], p, patch=pt)
            except TypeError:                                # the base revision's carrier has no patch argument
                _, _, _, t, b, nn = car.locate(car.patch_surface[pt], p)
            ray = mi.Ray3f(to_dr3(p + nn * 1e-3, mi.Point3f), to_dr3(-nn))
            si = fx.scene.ray_intersect(ray)
            hit = int(np.array(fx.shape_index(si))[0]) if bool(np.array(si.is_valid())[0]) else -1
            row = dict(patch=i, surface=int(car.patch_surface[i]), point=[round(float(x), 5) for x in p[0]],
                       normal=[round(float(x), 4) for x in nn[0]], hit=hit, hit_t=float(np.array(si.t)[0]),
                       chosen=i in chosen.get(gid, set()))
            for arm, kw in (("physical", {}),):
                resp = point_response(fx, car, i, [.5, .5, .5, .5], scale[i].tolist(), seed=17, **kw)
                wo, w, valid = resp(wi)
                w = w * valid[:, None]
                row[arm] = dict(valid=float(valid.double().mean()), weight=[float(x) for x in w.mean(0)],
                                wo_z_min=float(wo[valid][:, 2].min()) if bool(valid.any()) else None)
            rows.append(row)
        wsum = np.array([np.mean(x["physical"]["weight"]) for x in rows])
        report["groups"][str(gid)] = dict(
            candidates=len(rows), surfaces=sorted({x["surface"] for x in rows}),
            weight_median=float(np.median(wsum)), weight_min=float(wsum.min()), weight_max=float(wsum.max()),
            below_half_of_median=int((wsum < .5 * np.median(wsum)).sum()),
            wrong_hit=int(sum(x["hit"] != x["surface"] for x in rows)),
            chosen=[x for x in rows if x["chosen"]], rows=rows)
        print(json.dumps({k: v for k, v in report["groups"][str(gid)].items() if k != "rows"}), flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("view", "torch", "device", "patches", "specs", "randperm_fingerprint", "chosen")}))


if __name__ == "__main__":
    main()
