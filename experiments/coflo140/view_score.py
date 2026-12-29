"""Numbers of the pictures of view_run.py against path-traced references.

    python view_score.py <protocol.json> --out DIR --reference R0.npz --parts PARTS.npz --arm NAME [NAME ...]

DIR holds <scene>_view_h{0,1}.npz. R0.npz: the path-traced picture of WL140, whose orders add up to the whole image (R0 [half, order, H, W, 3], EMIT, surface).
PARTS.npz: parts_reference.py, a second path-traced picture split as the second-hit readout splits it.

Rows (kind, arm, band), relative L2 over 8 x 8 pixel blocks from two independent halves of both sides, so without their noise (ecro_d01b/stats_b.py):
  camera     total   the second-hit picture: L1, L2, Single-flight, explicit and the generator's part, against the whole image
  first hit  total   the first-hit picture, the default readout of CoFLO, against the whole image
  camera     n3p     Single-flight, explicit and the generator's part against the light of three events and more (counted from the camera; through glass see parts_reference.py)
  camera     tail    the generator's part alone against what it stands for: the states b_4 + ... read at the second hit, five events and more from the camera
  control    total   PARTS against R0: two path tracers, one estimate
Arm "without Global" is the picture without the generator's part. An emitter that is seen straight is no transport and is left out on both sides, except where glass
is seen first: that light came through the glass or was reflected by it.

Written: DIR/<scene>_view_scores.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ecro_d01b")]
import stats_b as SB                                                                   # noqa: E402

NONE = "without Global"


class Pictures:
    """Both halves [2, H, W, 3] of the pictures of a scene and of its references, and the mask of the pixels that are compared."""

    def __init__(self, folder, scene, reference, parts):
        self.files = [Path(folder) / f"{scene}_view_h{h}.npz" for h in (0, 1)] + [Path(reference), Path(parts)]
        *self.z, whole, split = map(np.load, self.files)
        glass = split["glass"].astype(bool)
        straight = lambda emit: emit * glass[..., None]                               # light of the emitters without an event: only what glass had a part in
        self.on = whole["surface"].astype(bool) | glass
        self.reference = dict(total=whole["R0"].sum(1) + straight(whole["EMIT"]), n3p=split["R0"][:, 2], tail=split["tail"])
        self.control = split["R0"].sum(1) + straight(split["EMIT"])
        self.camera = {"camera": self("L1") + self("L2") + straight(self("EMIT")), "first hit": self("first_L1") + straight(self("first_EMIT"))}

    def __call__(self, key):
        return np.stack([z[key] for z in self.z])

    def states(self, arm, readout="camera", physical=True):
        """The light read from states: Single-flight and explicit (physical), and the part of the generator `arm`."""
        tag = "part_" if readout == "camera" else "first_"
        x = self(tag + "single") + self(tag + "explicit") if physical else 0. * self(tag + "single")
        return x if arm == NONE else x + self(f"{tag}learned_{arm}")

    def picture(self, arm, band, readout="camera"):
        return self.states(arm, readout, band != "tail") + (self.camera[readout] if band == "total" else 0.)


def rows(p, arms, tolerance, se_max):
    out = []

    def row(kind, arm, band, x, y):
        st = SB.debiased(x[0], y[0], x[1], y[1], p.on)
        light = float(SB.lum(x.mean(0))[p.on].sum() / max(SB.lum(y.mean(0))[p.on].sum(), 1e-30))
        out.append(dict(kind=kind, arm=arm, band=band, against=None, eps=float(st["eps"]), se=st.get("se"), n_eff=st.get("n_eff"), energy=light,
                        verdict=SB.three_state(st["eps"], st.get("se"), tolerance, st.get("n_eff"), se_max=se_max)))

    row("control", "path tracer by parts", "total", p.control, p.reference["total"])
    for readout, bands in (("camera", ("total", "n3p", "tail")), ("first hit", ("total",))):
        for band in bands:
            for arm in (*arms, NONE):
                row(readout, arm, band, p.picture(arm, band, readout), p.reference[band])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--arm", nargs="+", required=True)
    a = ap.parse_args()
    import scenes
    P = scenes.protocol(HERE / a.protocol)
    p = Pictures(a.out, P["scene"], a.reference, a.parts)
    result = rows(p, a.arm, P["tolerance"], P["se_max"])
    (Path(a.out) / f"{P['scene']}_view_scores.json").write_text(json.dumps(dict(
        scene=P["scene"], rows=result, pixels=int(p.on.sum()), inputs={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in p.files}), indent=1), encoding="utf8")
    for r in result:
        print(f"{r['kind']:10s} {r['arm']:22s} {r['band']:6s} error {r['eps']:.4f} +- {r['se']:.4f}  light {r['energy']:.4f}  n_eff {r['n_eff']:.0f}  {r['verdict']}")


if __name__ == "__main__":
    main()
