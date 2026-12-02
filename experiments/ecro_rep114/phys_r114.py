"""WL114 T_PHYSICAL inputs (read-only copies; descriptive secondary reference).

Sources (Main checkout, branch ecro_lr3_adapter, never written): WL114 (Main) Stage B streams (selection / held views:
two independent 4,096-spp deep passes to camera event 24, keys phys_e1, phys_e2, phys_h, phys_c7_12, phys_c13_24) and WL115
FRESH references (N5-N8, SEQ_E). Light-edited states have no physical reference.
Camera identity: the source g-buffer's shape-id map must agree with this batch's ROI record (aux_<tag>, 8 x 8 lattice, centre
sub-pixel (4, 4)) on >= 98 % of pixels (the two use different sub-pixel positions, so exact equality is not expected).

python phys_r114.py     -> OUT/inputs_phys/phys_<tag>_<j>.npz + phys_manifest.json
"""
import os
from pathlib import Path

import numpy as np

import common_r114 as C
import views_r114 as VW

SRC = Path(os.environ.get("REP114_MAIN_RESULTS", r"C:\Projects\ReST-GI\results"))
KEYS = ("phys_e1", "phys_e2", "phys_h", "phys_c7_12", "phys_c13_24")


def source_tag(tag, v):
    if v["cls"] == "edited":
        return None if v.get("edit") == "light" else {"E_geo1": "SEQ_E_fresh_2_W0", "E_geo2": "SEQ_E_fresh_4_W0",
                                                       "E_geo3": "SEQ_E_fresh_5_W0", "E_geo4": "SEQ_D_independent_3_W0"}[tag]
    return tag


def main():
    V = VW.load()
    d = C.OUT / "inputs_phys"
    d.mkdir(parents=True, exist_ok=True)
    man = {}
    for tag, v in V.items():
        if v["cls"] not in ("dev", "hist", "held", "edited", "edit_base"):
            continue
        st = source_tag(tag, v)
        if st is None:
            man[tag] = {"available": False, "reason": "light-edited state: no physical reference"}
            continue
        fresh = st.startswith(("N5", "N6", "N7", "N8", "SEQ_E"))
        base = SRC / ("ecro_sr115/primary/refs" if fresh else "ecro_fd114/primary/stageB")
        srcs = [base / (f"ref_{st}_{j}.npz" if fresh else f"stream_{st}_{j}.npz") for j in range(2)]
        gsrc = base / f"gbuffer_{st}.npz"
        if not all(p.exists() for p in srcs):
            man[tag] = {"available": False, "reason": "missing source"}
            continue
        aux = np.load(C.OUT / "refs" / f"aux_{tag}.npz") if (C.OUT / "refs" / f"aux_{tag}.npz").exists() else None
        with np.load(gsrc) as z:
            gsid = z["sid"] if "sid" in z.files else None
        agree = float((np.asarray(gsid).reshape(aux["sid"].shape) == aux["sid"]).mean()) if (aux is not None and gsid is not None) else None
        for j, p in enumerate(srcs):
            with np.load(p) as z:
                arr = {k: z[k].astype(np.float32) for k in KEYS}
            np.savez_compressed(d / f"phys_{tag}_{j}.npz", **arr)
        man[tag] = {"available": True, "source_tag": st, "sources": {str(p): C.sha(p) for p in srcs},
                    "gbuffer_sid_agreement": agree, "camera_identity_ok": agree is not None and agree >= 0.98}
        print("PHYS", tag, st, agree, flush=True)
    C.write(d / "phys_manifest.json", man)


if __name__ == "__main__":
    main()
