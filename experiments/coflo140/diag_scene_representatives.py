"""WL140 development diagnostic (no result of the batch): do the operator representatives of a target scene land on
their own surface? (Worklog 4.1: a representative whose probe ray hits another surface compiles a zero or a foreign
operator.) Builds the scene configuration of a frozen protocol as scene_run.py does, draws the representatives with
the protocol's rule seed and reports, per material group: the representative, whether it lands, the groups listed as
`unverified`, and the share of the group's patch centres that land.

    python diag_scene_representatives.py <tree> <protocol json> <out json>
"""

import json
import sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
HERE = tree / "experiments/coflo140"
sys.path[:0] = [str(tree), str(HERE), str(tree / "experiments/ecro_d01b")]
import torch                                                  # noqa: E402
import mitsuba as mi                                          # noqa: E402

mi.set_variant("cuda_ad_rgb")
import scenes                                                 # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier            # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter  # noqa: E402


def main():
    P = json.loads(Path(sys.argv[2]).read_text(encoding="utf8"))
    if isinstance(P["layout_rule"], str):
        P["layout_rule"] = json.loads((HERE / P["layout_rule"]).read_text(encoding="utf8"))["layout_rule"]
    name = P["scene"]
    scene = scenes.load(name, mi)
    adapter = MeshSceneAdapter(scene, P["patch_size"], back=P["back"], sizes=P.get("sizes"), budget=P.get("surface_budget"), mesh=dict(partition="grid"))
    car = SurfaceCarrier(adapter.specs, device="cuda")
    groups = MaterialGroups(adapter, car)
    reps = groups.representatives(per_group=1, seed=P["layout_rule"]["seed"])
    report = dict(scene=name, protocol=Path(sys.argv[2]).name, patches=int(car.NP), groups=len(groups),
                  rule_seed=P["layout_rule"]["seed"], unverified=list(groups.unverified), rows=[])
    for g, patches in groups.coverage():
        row = dict(group=g, id=groups.info[g]["id"], bsdf=groups.info[g]["bsdf"], patches=int(len(patches)))
        if g in reps:
            p = torch.tensor([reps[g][0][0]], device=car.device)
            q = torch.full((1, 4), .5, dtype=torch.float64, device=car.device)
            row.update(representative=int(p[0]), lands=bool(groups._lands(p, q)[0]),
                       area_of_largest=float(car.patch_area[p[0]] / car.patch_area[patches].max()))
        if len(patches):
            q = torch.full((len(patches), 4), .5, dtype=torch.float64, device=car.device)
            row["centres_landing"] = float(groups._lands(patches, q).double().mean())
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
    dest = Path(sys.argv[3])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    main()
