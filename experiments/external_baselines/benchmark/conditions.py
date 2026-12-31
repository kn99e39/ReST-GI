"""conditions.py: the conditions of the baseline benchmark: scenes, motions and cameras, drawn once from a stated seed, and the files that every program reads. CPU only.

    python conditions.py C:/Projects/Baseline_Benchmark

A motion is five numbers in [0, 1] a frame, one for each group of parts (experiments/coflo150/profile_moving.py, path_of): x_g(k) = .5 + .5 sin(2 pi (n_g k / 48 + p_g)).
  dev      the motion on which every method of this project was developed and tuned, with the scene's own camera. It is run for comparison with earlier numbers and never goes into a table as evidence.
  m1, m2   n_g from {1, 2} and p_g from [0, 1), drawn here.
A camera is the scene's own, moved as a rigid body: turned about the vertical axis and about its own horizontal axis through the point it looks at, and brought closer. ``own``: the scene's; ``c1``: drawn here, the first draw that is valid.
Valid: nothing of the scene lies between the point looked at and the camera other than the thing looked at itself, nothing is closer to the camera than .3 of the scene's units, and the camera is inside of the scene's bounds. The rule is geometry
alone; no image is looked at before a camera is taken. The three Spaceship scenes have the same motions and the same camera, which has to be valid in all three."""
import json, sys, shutil, hashlib
from pathlib import Path
import numpy as np

SEED, FRAMES, WARM = 20261231, 48, 192
OUT = Path(sys.argv[1]); MEDIA = OUT / "media"; DEV = ((1, 0.), (1, .25), (2, .1), (1, .4), (1, .9))
ROOT = "C:/Users/dna10/ReST-GI-Datasets/external/original/dnr_repo/repo/scenes/dining-room/scene.xml"; SHIPS = "C:/Projects/ReST-GI/datasets/"
SCENES = dict(dining=dict(media="DiningRoom", xml=ROOT, size=(512, 512), depth=8, look=10.),
              ship=dict(media="Spaceship", xml=SHIPS + "Spaceship/scene.xml", size=(640, 360), depth=65, look=3.9),
              pillars=dict(media="SpaceshipPillars", xml=SHIPS + "SpaceshipPillars/scene_pillars.xml", size=(640, 360), depth=65, look=3.9),
              floor=dict(media="SpaceshipPillarsFloor", xml=SHIPS + "SpaceshipPillars/scene_pillars_floor.xml", size=(640, 360), depth=65, look=3.9))
FAMILY = dict(dining="dining", ship="ship", pillars="ship", floor="ship")


def text(folder):
    """The camera and the bounds of an exported scene."""
    t = {l.split()[0]: np.array([float(x) for x in l.split()[1:]]) for l in open(folder / "scene.txt") if l.split()[0] in ("eye", "right", "up", "forward", "bounds")}
    return t


def moved(t, yaw, pitch, near, look):
    """(4 x 4 rigid motion of the camera, its new eye and axes)."""
    f = t["forward"] / np.linalg.norm(t["forward"]); at = t["eye"] + look * f; y, r = np.array([0., 1, 0]), t["right"] / np.linalg.norm(t["right"])
    def about(a, w): w = np.radians(w); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K
    R = about(y, yaw) @ about(r, pitch); eye = at + near * (R @ (t["eye"] - at)); M = np.eye(4); M[:3, :3], M[:3, 3] = R, eye - R @ t["eye"]
    return M, dict(eye=eye, right=R @ t["right"], up=R @ t["up"], forward=R @ t["forward"]), at


def reach(scene, mi, a, b):
    """Distance from a towards b at which something is met (inf: nothing before b)."""
    d = b - a; n = np.linalg.norm(d); si = scene.ray_intersect(mi.Ray3f(mi.Point3f(*a.tolist()), mi.Vector3f(*(d / n).tolist()))); t = float(np.asarray(si.t).ravel()[0]); return t if t < n else np.inf


def main():
    import mitsuba as mi
    mi.set_variant("scalar_rgb"); rng = np.random.default_rng(SEED); (OUT / "poses").mkdir(parents=True, exist_ok=True); made = dict(seed=SEED, frames=FRAMES, warm=WARM, scored=list(range(0, FRAMES, 4)), motions={}, cameras={}, scenes={})
    for fam in ("dining", "ship"):
        made["motions"][fam] = dict(dev=[list(x) for x in DEV], **{m: [[int(n), float(p)] for n, p in zip(rng.integers(1, 3, 5), rng.random(5))] for m in ("m1", "m2")})
        for m, w in made["motions"][fam].items():
            x = [[.5 + .5 * np.sin(2 * np.pi * (n * k / FRAMES + p)) for n, p in w] for k in range(-WARM, FRAMES)]; (OUT / "poses" / f"{fam}_{m}.txt").write_text("".join(" ".join(f"{v:.12g}" for v in r) + "\n" for r in x), newline="\n")
    for fam in ("dining", "ship"):
        members = [s for s in SCENES if FAMILY[s] == fam]; loaded = {s: mi.load_file(SCENES[s]["xml"], resx=64, resy=64) for s in members}; tries = []
        while True:
            yaw, pitch, near = rng.uniform(-30, 30), rng.uniform(-10, 5), rng.uniform(.8, 1.); bad = None
            for s in members:
                t = text(MEDIA / "own" / SCENES[s]["media"]); M, c, at = moved(t, yaw, pitch, near, SCENES[s]["look"]); lo, hi = t["bounds"][:3], t["bounds"][3:]
                if not (np.all(c["eye"] > lo) and np.all(c["eye"] < hi)): bad = f"{s}: outside of the bounds"; break
                ways = [c["forward"] + u * c["right"] + v * c["up"] for u in np.linspace(-1, 1, 25) for v in np.linspace(-1, 1, 25)]
                close = min(reach(loaded[s], mi, c["eye"], c["eye"] + 100 * w / np.linalg.norm(w)) for w in ways)
                if close < .3: bad = f"{s}: something at {close:.2f} before the camera"; break
                first = reach(loaded[s], mi, t["eye"], at); new = reach(loaded[s], mi, c["eye"], at)          # (what the scene's own camera sees first on its way there, and the new one)
                if np.isfinite(new) and new < .5 * (first if np.isfinite(first) else SCENES[s]["look"]) * near: bad = f"{s}: the view is blocked at {new:.2f}"; break
            tries.append(dict(yaw=yaw, pitch=pitch, near=near, refused=bad))
            if bad is None: break
        made["cameras"][fam] = dict(own=dict(yaw=0., pitch=0., near=1.), c1=tries[-1], tries=tries)
        for s in members:
            src = MEDIA / "own" / SCENES[s]["media"]; dst = MEDIA / "c1" / SCENES[s]["media"]
            if dst.exists(): shutil.rmtree(dst)
            shutil.copytree(src, dst); M, c, at = moved(text(src), yaw, pitch, near, SCENES[s]["look"]); lines = (src / "scene.txt").read_text().splitlines()
            (dst / "scene.txt").write_text("\n".join(f"{l.split()[0]} " + " ".join(f"{v:.9g}" for v in c[l.split()[0]]) if l.split() and l.split()[0] in c else l for l in lines) + "\n", newline="\n")
            made["scenes"][s] = dict(SCENES[s], family=fam, camera_motion=dict(own=np.eye(4).tolist(), c1=M.tolist()), files={f"{c_}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for c_ in ("own", "c1") for p in sorted((MEDIA / c_ / SCENES[s]["media"]).iterdir())})
    (OUT / "conditions.json").write_text(json.dumps(made, indent=1), newline="\n"); print(json.dumps(dict(motions=made["motions"], cameras=made["cameras"]), indent=1))


if __name__ == "__main__": main()
