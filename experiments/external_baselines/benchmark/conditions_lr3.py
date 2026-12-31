"""conditions_lr3.py: the living room (LR3) for the benchmark, in a folder of its own with the same structure (C:/Projects/Baseline_Benchmark/lr3); conditions.py for the other scenes. CPU only.

    python conditions_lr3.py C:/Projects/Baseline_Benchmark/lr3

Nine numbers a frame (src_lr3/Scenes/export_lr3.py), each going to and fro between two ends: lo + (hi - lo) (.5 + .5 sin(2 pi (n k / 48 + p))), n from {1, 2}, p from [0, 1), drawn from the seed; dev, m1, m2 and the camera c1 are all drawn here, for nothing was ever tuned on a motion of this scene.
Ends: the ranges in which this project's generators are trained (experiments/coflo140c/moves.json) without the places that make no sense: the vase stands still, for elsewhere it goes through its shelf or hangs in the air; the plant stays on its table (z from -.17 to 0).
A motion is valid if the table never touches the sofa: z_table + .3333 |cos t| + .3509 |sin t| < .748 + z_sofa (boxes; measured by the session that trains the scene)."""
import json, os, shutil, sys, hashlib
from pathlib import Path
import numpy as np
from conditions import FRAMES, WARM, moved, reach, text

OUT = Path(sys.argv[1]); SEED = 2026123101; XML = "C:/Projects/ReST-GI/results/coflo140a/from69/scene_lr3_local/scene_local.xml"
ENDS = np.array([(0, 1), (0, 1), (-1, 1), (0, 1), (1.2 / 1.55,) * 2, (0, 1), (0, 1), (0, 1), (.18 / .35, 1)], float)
real = lambda x: (-.5 + .5 * x[1], np.radians(45 * x[2]), -.45 + .55 * x[3])                    # z of the table, its turn, z of the sofa
apart = lambda x: (lambda z, t, s: z + .3333 * abs(np.cos(t)) + .3509 * abs(np.sin(t)) < .748 + s)(*real(x))

if __name__ == "__main__":
    import mitsuba as mi
    mi.set_variant("scalar_rgb"); rng = np.random.default_rng(SEED); motions, tries = {}, {}
    for m in ("dev", "m1", "m2"):
        tries[m] = 0
        while True:
            w = [[int(n), float(p)] for n, p in zip(rng.integers(1, 3, 9), rng.random(9))]; tries[m] += 1; x = np.array([[lo + (hi - lo) * (.5 + .5 * np.sin(2 * np.pi * (n * k / FRAMES + p))) for (n, p), (lo, hi) in zip(w, ENDS)] for k in range(-WARM, FRAMES)])
            if all(apart(r) for r in x): break
        motions[m] = w; (OUT / "poses" / f"lr3_{m}.txt").write_text("".join(" ".join(f"{v:.12g}" for v in r) + "\n" for r in x), newline="\n")
    src = OUT / "media/own/LivingRoom3"; t = text(src); scene = mi.load_file(XML, resx=64, resy=36); f = t["forward"] / np.linalg.norm(t["forward"]); look = reach(scene, mi, t["eye"], t["eye"] + 100 * f); cams = []
    while True:                                                                                 # the rule of conditions.py
        yaw, pitch, near = rng.uniform(-30, 30), rng.uniform(-10, 5), rng.uniform(.8, 1.); M, c, at = moved(t, yaw, pitch, near, look); lo, hi = t["bounds"][:3], t["bounds"][3:]; bad = None
        if not (np.all(c["eye"] > lo + .1) and np.all(c["eye"] < hi - .1)): bad = "outside of the room"
        else:
            close = min(reach(scene, mi, c["eye"], c["eye"] + 100 * w / np.linalg.norm(w)) for w in [c["forward"] + u * c["right"] + v * c["up"] for u in np.linspace(-1, 1, 25) for v in np.linspace(-1, 1, 25)]); new = reach(scene, mi, c["eye"], at)
            if close < .3: bad = f"something at {close:.2f} before the camera"
            elif np.isfinite(new) and new < .5 * look * near: bad = f"the view is blocked at {new:.2f}"
        cams.append(dict(yaw=yaw, pitch=pitch, near=near, refused=bad))
        if bad is None: break
    dst = OUT / "media/c1/LivingRoom3"; shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
    (dst / "scene.txt").write_text("\n".join(f"{l.split()[0]} " + " ".join(f"{v:.9g}" for v in c[l.split()[0]]) if l.split() and l.split()[0] in c else l for l in (src / "scene.txt").read_text().splitlines()) + "\n", newline="\n")
    made = dict(seed=SEED, frames=FRAMES, warm=WARM, scored=list(range(0, FRAMES, 4)), motions=dict(lr3=motions), tries=tries, ends=ENDS.tolist(), cameras=dict(lr3=dict(own=dict(yaw=0., pitch=0., near=1.), c1=cams[-1], tries=cams)),
                scenes=dict(lr3=dict(media="LivingRoom3", xml=XML, size=[640, 360], depth=16, look=float(look), family="lr3", camera_motion=dict(own=np.eye(4).tolist(), c1=M.tolist()), files={f"{q}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for q in ("own", "c1") for p in sorted((OUT / "media" / q / "LivingRoom3").iterdir())})))
    (OUT / "conditions.json").write_text(json.dumps(made, indent=1), newline="\n"); print("tries", tries, len(cams), "camera", cams[-1], "look", look)
