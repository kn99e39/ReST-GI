"""lr3.py: WL154A: LR3 (640 x 360, 7,052 patches, the atlas partition) at the first hit by the renderer of the code that is on the path, against path tracing: the light that has been scattered twice (no generator: R = S E1), without noise.

    python lr3.py out.npz out.json reference.npz       reference.npz: made at the first call (path traced to depth 3 less depth 2, 2,048 samples)

Both of its scripts for the scene are those of worklog 140B (another session's; COFLO154A_SCENE: the folder with fast.py), which load LR3 (COFLO140_LR3) and compile its responses once (COFLO140B_KEPT).
out.json: the error in blocks of 8 x 8 pixels, over the image and on the walls; the light; the milliseconds of an update when the sofa has moved by a centimetre (relation, covered parts, source and the first two states)."""

import json
import os
import sys
import time

import coflo                                                            # noqa: F401  (first: the code to be measured)
import coflo.rendering.first_hit as first_hit
import coflo.transport.split_states as split_states

if not hasattr(split_states, "smallest_patches"):                       # gone with the setting ``small`` (worklog 156A); fast.py names it at its import and calls it for that setting alone
    split_states.smallest_patches = None
sys.path.insert(0, os.environ["COFLO154A_SCENE"])
from fast import Scene, mi, np, torch                                   # noqa: E402


def blocks(x, y, on=None):
    H, W = (n // 8 * 8 for n in x.shape[:2])
    mean = lambda z: z[:H, :W].reshape(H // 8, 8, W // 8, 8, -1).mean((1, 3))
    d, m = mean(x) - mean(y), np.ones((H // 8, W // 8), bool) if on is None else mean(on[..., None].astype(float))[..., 0] > .99
    return float(np.sqrt((d[m] ** 2).mean()) / mean(y)[m].mean())


def main(out, table, reference):
    scene = Scene("lr3").compile()
    ad, car = scene.adapter, scene.carrier
    W, H = ad.resolution
    if not os.path.isfile(reference):
        traced = [sum(np.asarray(mi.render(ad.mitsuba_scene, integrator=mi.load_dict(dict(type="path", max_depth=d, rr_depth=100)), spp=32, seed=1000 * d + k))[..., :3].astype(np.float64) for k in range(64)) / 64 for d in (2, 3)]
        np.savez(reference, n2=(traced[1] - traced[0]).astype(np.float32))
    y = np.load(reference)["n2"].astype(np.float64)
    r = first_hit.FirstHitRenderer(ad, car, scene.operators, scene.spatial, None, (scene.features, scene.frame), clusters=True, **({"price": None} if os.environ.get("COFLO154A_FULL") else {}))
    r.update()
    x = sum(r.image(32, 50 + k)[1]["H"].cpu().numpy().reshape(H, W, 3) for k in range(4)) / 4
    cam = r._camera(r._view(1, 3, middle=True), r.chains)
    _, rec = cam.trace_first()
    wall = np.zeros(H * W, bool)
    wall[rec["pixel"][car.patch_surface[rec["address"][1]] == car.index["Walls"]].cpu().numpy()] = True
    wall, ms, now, wait = wall.reshape(H, W), [], time.perf_counter, torch.cuda.synchronize
    row = dict(blocks=blocks(x, y), blocks_walls=blocks(x, y, wall), light=float(x.mean() / y.mean()))
    for k in range(12):
        scene.place({"sofa": ([0, 0, -.01 * (k + 1)], 0.)}, mitsuba=False)
        wait()
        t = now()
        r.update(), wait()
        ms.append(1e3 * (now() - t))
    row["update_ms"] = float(np.median(ms[4:]))
    np.savez_compressed(out, reference=y.astype(np.float32), image=x.astype(np.float32), wall=wall)
    json.dump(row, open(table, "w"), indent=1)
    print({k: round(v, 4) for k, v in row.items()}, f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main(*sys.argv[1:4])
