"""Diagnostic rows of one target-scene arm against the part of the reference the carrier can hold (WL140).

Reads the outputs of scene_run.py (two halves of an arm) and of reference_split.py, and repeats the camera rows of
scene_run.py score with 'rest' in the place of R0: the path-traced light none of whose scattering events lies on a
shape outside the carrier (the glass canopy of Spaceship). The statistic, the pixels and the three-state rule are
those of the scored rows. These rows are a labelled diagnostic: they change no finding label of the protocol; they
say how much of a difference from R0 is the light that arrives by way of such a shape, which the protocol declares as
not represented.

    python score_split.py <protocol json> --arm oracle
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/ecro_d01b"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import stats_b as SB
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    out = Path(a.out) if a.out else ROOT / P["out"]
    name, tag = P["scene"], f"{P['scene']}_{a.arm}"
    z = [np.load(out / f"{tag}_h{h}.npz") for h in range(2)]
    ref = np.load(out / f"{name}_R0.npz")
    split = np.load(out / f"{name}_R0_split.npz")
    rest, every, r0 = split["rest"], split["all"], ref["R0"]    # [2, 3, H, W, 3]
    mask = z[0]["roi_surface"] & z[1]["roi_surface"] & ref["surface"]
    pair = lambda key: np.stack([z[0][key], z[1][key]])
    has = lambda key: key in z[0].files
    rows = []

    def row(kind, arm_name, against, band, x, r):
        st = SB.debiased(x[0], r[0], x[1], r[1], mask)
        se = st.get("se", float("nan"))
        energy = float(SB.lum(x.mean(0))[mask].sum() / max(SB.lum(r.mean(0))[mask].sum(), 1e-30))
        rows.append(dict(kind=kind, arm=arm_name, against=against, band=band, eps=float(st["eps"]),
                         se=None if se is None else float(se), n_eff=st.get("n_eff"), energy=energy,
                         verdict=SB.three_state(st["eps"], se, P["tolerance"], st.get("n_eff"), se_max=P["se_max"])))

    single = pair("part_single")
    n3 = {}
    if has("part_explicit_orders") and has("phys_Yh"):
        n3["orders"] = single + pair("part_explicit_orders")
    if has("part_learned"):
        n3["noG"] = single + pair("part_explicit")
        n3["prod"] = single + pair("part_explicit") + pair("part_learned")
    phys_n3 = pair("phys_Y2") + (pair("phys_Yh") if has("phys_Yh") else 0)
    # the split reference against the scored one (check), and how much of each band the carrier cannot hold
    share = {}
    for k, band in enumerate(("n1", "n2", "n3p")):
        row("check", "split reference, every path", "R0", band, every[:, k], r0[:, k])
        total = float(SB.lum(every[:, k].mean(0))[mask].sum())
        share[band] = 1.0 - float(SB.lum(rest[:, k].mean(0))[mask].sum()) / max(total, 1e-30)
    row("camera", "L1", "rest", "n1", pair("L1"), rest[:, 0])
    row("camera", "L2", "rest", "n2", pair("L2"), rest[:, 1])
    row("control", "phys", "rest", "n3p", phys_n3, rest[:, 2])
    for k, v in n3.items():
        row("camera", k, "rest", "n3p", v, rest[:, 2])
        row("camera", k, "rest", "total", pair("L1") + pair("L2") + v, rest.sum(1))
    result = dict(protocol=P.get("name"), scene=name, arm=a.arm, roi_pixels=int(mask.sum()), pixels=int(mask.size),
                  what="diagnostic: rows against the path-traced light that scatters on carrier surfaces only (rest of "
                       "reference_split.py); no finding label of the protocol follows from them",
                  share_of_reference_outside_the_carrier=share, rows=rows)
    (out / f"{tag}_scores_split.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    for r in rows:
        print(f"{r['kind']:8s} {r['arm']:28s} vs {r['against']:5s} {r['band']:6s} eps {r['eps']:.4f} se {r['se']:.4f} "
              f"n_eff {r['n_eff']:.0f} energy {r['energy']:.4f} {r['verdict']}")
    print(json.dumps(share))


if __name__ == "__main__":
    main()
