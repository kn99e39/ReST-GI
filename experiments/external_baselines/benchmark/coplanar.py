"""coplanar.py: the living room's shelf lies with its back in the plane of the wall (z = 0): which of the two a ray meets is left to the renderer, and their materials differ. What the pixels that see this place do to the scores of the scene. CPU only.

    python coplanar.py          -> C:/Projects/Baseline_Benchmark/lr3/coplanar.json: scores with these pixels (as in the tables) and without them (the reference is put in their place), and their share of the image"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from score import read, score
L = Path("C:/Projects/Baseline_Benchmark/lr3"); C = json.loads((L / "conditions.json").read_text()); S = C["scenes"]["lr3"]; w, h = S["size"]


def mask():
    """[H, W]: pixels one of whose nine rays (in the pixel, evenly) ends in the plane of the wall on the shelf's back. Nothing that moves is nearer than the shelf there but the plant, so the scene at rest will do: a pixel too many costs nothing."""
    import mitsuba as mi
    mi.set_variant("scalar_rgb"); s = mi.load_file(S["xml"], resx=w, resy=h); shelf = next(x for x in s.shapes() if x.id() == "WhitePaint_0001"); p = mi.traverse(shelf); V, F = np.array(p["vertex_positions"]).reshape(-1, 3), np.array(p["faces"]).reshape(-1, 3); back = V[F][(np.abs(V[F][..., 2]) < 1e-4).all(1)][..., :2]
    t = {l.split()[0]: np.array([float(x) for x in l.split()[1:]]) for l in open(L / "media/c1/LivingRoom3/scene.txt") if l.split()[0] in ("eye", "right", "up", "forward")}; out = np.zeros((h, w), bool)
    for a in (1 / 6, .5, 5 / 6):
        for b in (1 / 6, .5, 5 / 6):
            x, y = np.meshgrid(2 * (np.arange(w) + a) / w - 1, 1 - 2 * (np.arange(h) + b) / h); d = t["forward"] + x[..., None] * t["right"] + y[..., None] * t["up"]; q = t["eye"][:2] - t["eye"][2] / d[..., 2:] * d[..., :2]
            for A, B, D in back: c = lambda u, v: (v[0] - u[0]) * (q[..., 1] - u[1]) - (v[1] - u[1]) * (q[..., 0] - u[0]); e = np.stack([c(A, B), c(B, D), c(D, A)]); out |= (e >= 0).all(0) | (e <= 0).all(0)
    return out


def one(a):
    d, M = a; ks = [int(f.stem[6:]) - C["warm"] for f in sorted(d.glob("frame_*.f32"))]; D = np.load(d / "denoised.npy") if (d / "denoised.npy").exists() else None; out = {}
    for what in ("raw", "denoised"):
        r = []
        for i, k in enumerate(ks):
            H = np.load(L / "references" / d.parent.name / f"frame_{k:02d}.npz")["halves"].astype(np.float64); x = read(d / f"frame_{C['warm'] + k:05d}.f32", w, h) if what == "raw" else D[i].astype(np.float64); y = np.where(M[..., None], H.mean(0), x); r.append((score(x, H), score(y, np.where(M[..., None], H.mean(0), H))))
        out[what] = [{q: float(np.mean([z[n][q] for z in r])) for q in ("E", "E_64", "psnr", "ssim")} for n in (0, 1)]
    return f"{d.parent.name}/{d.name}", out


if __name__ == "__main__":
    M = mask(); np.save(L / "coplanar_mask.npy", M); print(f"{100 * M.mean():.2f} % of the pixels"); runs = [d for c in ("lr3_c1_m1", "lr3_c1_m2") for d in sorted((L / "runs/quality" / c).glob("*_s1"))]
    with ProcessPoolExecutor(12) as pool: out = dict(pool.map(one, [(d, M) for d in runs]))
    (L / "coplanar.json").write_text(json.dumps(dict(share=float(M.mean()), runs=out), indent=1))
    for n in ("pt_16_s1", "pt_32_s1", "pt_128_s1", "nrc_32_s1", "nrc_64_s1", "restir_2_s1", "restir_4_s1"):
        for what in ("raw", "denoised"): a, b = ({q: np.mean([out[f"{c}/{n}"][what][i][q] for c in ("lr3_c1_m1", "lr3_c1_m2")]) for q in ("E", "E_64", "psnr")} for i in (0, 1)); print(f"{n:13s}{what:9s} PSNR {a['psnr']:.2f} -> {b['psnr']:.2f}   E {a['E']:.5f} -> {b['E']:.5f}   E_64 {a['E_64']:.6f} -> {b['E_64']:.6f}")
