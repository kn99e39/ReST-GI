"""denoise.py spaceship|lego poses.txt out.npz name=image.f32@pose ..: the OptiX denoiser of the local driver on images of DiningBench, guided by albedo and normals that Mitsuba finds at the pose (64 samples; their time is not in the numbers)."""
import json, os, sys, time
sys.argv_ = sys.argv; name, poses, out, items = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
import numpy as np
text = open("reference_fhd.py", encoding="utf8").read(); head = text[text.index("import os, sys, time"):text.index("for k in [int(x) for x in sys.argv[5:]]:")]
sys.argv = ["reference_moved.py", name, poses, out, "64"]; exec(head)                                                    # the scene and its moving parts
W, H = scene.sensors()[0].film().size(); den = mi.OptixDenoiser((int(W), int(H)), albedo=True, normals=True, temporal=False); to_sensor = scene.sensors()[0].world_transform().inverse(); result, ms, guides = {}, [], {}
aov = mi.load_dict(dict(type="aov", aovs="albedo:albedo,nn:sh_normal"))
for item in items:
    tag, rest_ = item.split("="); path, k = rest_.split("@"); k = int(k)
    if k not in guides:
        for n, P in rest.items():
            R, about = turn(n, k); g, t = moves[n]; params[f"{n}.vertex_positions"] = mi.Float((((P - big * about) @ R.T) + big * (about + poses[k][g] * t)).astype(np.float32).ravel())
        params.update()
        for n, N in shaded.items(): params[f"{n}.vertex_normals"] = mi.Float((N @ turn(n, k)[0].T).astype(np.float32).ravel())
        params.update(); a = np.asarray(mi.render(scene, integrator=aov, spp=64, seed=5))[..., -6:].astype(np.float32); guides[k] = np.nan_to_num(a[..., :3]), np.nan_to_num(a[..., 3:])
    x = np.fromfile(path, np.float32).reshape(int(H), int(W), 4)[..., :3].copy(); al, no = guides[k]; dr.sync_thread(); t0 = time.perf_counter()
    X, A, N_ = mi.TensorXf(x), mi.TensorXf(al), mi.TensorXf(no); dr.eval(X, A, N_); dr.sync_thread()
    for _ in range(9): t0 = time.perf_counter(); y = den(X, albedo=A, normals=N_, to_sensor=to_sensor); dr.eval(y); dr.sync_thread(); ms.append(1e3 * (time.perf_counter() - t0))
    result[f"{tag}|{k}"] = np.asarray(y)[..., :3].astype(np.float32)
np.savez(out, **result); print(f"{len(items)} images, denoiser {np.median(ms):.2f} ms (median, inputs on the device), guides at {sorted(guides)}", flush=True); os._exit(0)
