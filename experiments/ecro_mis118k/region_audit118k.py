"""Post-run exact recomputation and exploratory mask attribution from frozen renders."""

import argparse
from pathlib import Path
import re

import numpy as np

from evidence118k import CAMERAS, HIGH, T, combine, comparison, guides, load, load_npz, save_json

REGIONS = {
    "painted_car_shell": "^carShell__",
    "wheel_rims": "^TireRim__",
    "tyres": "^TireRubber__",
    "wheel_assembly": "^(Tire|brakeAssembly)",
    "floor": "^Floor__",
    "rear_diffuser_exhaust": "^(rearDiffuser|exhaust)__",
    "rear_lamps": "^taillight__",
    "opaque_headlight_reflectors": "^lights(Interior__|Reflector|Outline)",
}


def audit(root, scene):
    manifest = load(root/"owner_scene_validation.json")
    lr = T.L3.LR3(manifest[f"{scene}_path"])
    cams = list(load(Path(manifest["camera_path"]))["cameras"].values())
    variant = int(scene=="opaque")
    for view in CAMERAS:
        tag = f"cam{view:02d}"
        dst = root/scene/tag
        if (dst/"exploratory_regions.json").exists():
            continue
        expected = load(dst/"metrics.json")
        count = len(expected["ladder"])
        ref=[]
        for replica in range(4):
            data=combine([load_npz(dst/f"reference_t{tier}_r{replica}.npz") for tier in range(count)])
            ref.append(sum(data[k] for k in HIGH))
        readout=[load_npz(dst/f"readout{r}.npz") for r in range(4)]
        base=load_npz(root/scene/f"regions_{tag}.npz")
        masks=guides(lr,cams[view],variant,view,root,selectors=REGIONS,persist=False)
        for key in ("full","native_back_clamp","fender_parent_16682","fender_slot_1067650"):
            if key in base:
                np.testing.assert_array_equal(masks[key],base[key])
        scores,_=comparison(np.stack(ref),readout,masks)
        for scale,d in scores["full"].items():
            prev=expected["regions"]["full"][str(scale)]
            for k in ("relative_l1","signed_bias","reference_se","table_se","readout_se","independent_residual_rms"):
                np.testing.assert_allclose(d[k],prev[k],rtol=1e-12,atol=1e-13)
        ids={k:[name for name in lr.shape_ids if re.search(expr,name,re.I)]
             for k,expr in REGIONS.items()}
        save_json(dst/"exploratory_regions.json",dict(primary_metrics_reproduced=True,shape_ids=ids,regions=scores))
        T.save(root/scene/f"exploratory_masks_{tag}.npz",**masks)
        print("REPLAY",scene,tag,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("scene",choices=("original","opaque"))
    a=ap.parse_args()
    audit(a.root,a.scene)
