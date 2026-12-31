"""falcor_run.py: Falcor 9 (path tracing or ReSTIR PT Enhanced) on a scene of the benchmark, without a window.

    falcor_run.sh <spec.json>       spec: {"root", "scene", "camera", "poses" (file), "out", "save": [frames], "mode": "ref" | "restir", "spp", "bounces" (events that scatter, as --vertices of DiningBench), "frames" (all poses by default), "pattern", "box": true (a scene with a box filter), "options": {..}, "sub": n, "hold": n, "mean_from": n (restir: frame_00000 is the mean of the frames from there on)}

ref: the pose of the first frame, ``hold`` frames of ``spp`` samples averaged (outputs frame_00000.f32). restir: every pose of the file in turn, one after another; frames.csv has the wall clock of a frame, from the edit of the scene to the idle device. Images as DiningBench writes them (RGBA float32)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
S = json.loads(Path(sys.argv[1]).read_text()); root = Path(S["root"]); folder = root / "media_falcor" / S["scene"]; w, h = json.loads((folder / "scene.json").read_text())["size"]; FPS = 60
os.environ["FALCOR_BENCH"] = json.dumps(dict(folder=folder.as_posix(), poses=S["poses"], camera=S["camera"], fps=FPS))
os.environ["FALCOR_BENCH_SEED"] = str(100_003 * S.get("seed", 0))          # (read by the path tracer and by the jitter of the camera)
import falcor
falcor.Logger.verbosity = falcor.Logger.Level.Warning
out = Path(S["out"]); out.mkdir(parents=True, exist_ok=True); device = falcor.Device(type=falcor.DeviceType.D3D12, gpu=0, enable_debug_layer=False); T = falcor.Testbed(width=w, height=h, create_window=False, device=device); T.show_ui = False
g = T.create_render_graph("bench"); restir = S["mode"] == "restir"; B = S["bounces"]
options = dict(samplesPerPixel=S["spp"], maxSurfaceBounces=B, maxDiffuseBounces=B, maxSpecularBounces=B, maxTransmissionBounces=B, useRussianRoulette=False, emissiveSampler="Power", tracePassMode="MinimalPayload" if restir else "InlineQuery" if S.get("inline") else "MinimalPayload", useReSTIRPT=restir); options.update(S.get("options", {}))
pattern = S.get("pattern", "Tent"); pattern = "Box" if pattern == "Tent" and S.get("box") else pattern
g.create_pass("V", "VBufferRT", dict(samplePattern=pattern, sampleCount=0 if pattern != "Center" else 1, useAlphaTest=False)); g.create_pass("P", "PathTracer", options)
for a, b in (("V.vbuffer", "P.vbuffer"), ("V.viewW", "P.viewW"), ("V.mvec", "P.mvec")): g.add_edge(a, b)
sub, last = S.get("sub", 1), "P.color"          # sub: an image is the mean of so many frames of Falcor at one pose, each with its own jitter
if sub > 1: g.create_pass("A", "AccumulatePass", dict(enabled=True, precisionMode="Single", autoReset=False)); g.add_edge("P.color", "A.input"); last = "A.output"
g.mark_output(last); T.render_graph = g
t = time.time(); T.load_scene(str(Path(__file__).with_name("scene.pyscene"))); T.clock.framerate = FPS; T.clock.pause(); n = len(np.loadtxt(S["poses"], ndmin=2)); print(f"loaded in {time.time() - t:.1f} s, {n} poses", flush=True)
image = lambda: np.asarray(T.render_graph.get_output(last).to_numpy()).reshape(h, w, -1)[..., :3].astype(np.float64)
def write(k, x): np.concatenate([x, np.ones((h, w, 1))], 2).astype(np.float32).tofile(out / f"frame_{k:05d}.f32")
if not restir:
    total = 0.; T.clock.frame = 0; t = time.time()
    for i in range(S["hold"]): T.frame(); total = total + np.nan_to_num(image(), posinf=0., neginf=0.)
    write(0, total / S["hold"]); print(f"{S['hold']} x {S['spp']} samples in {time.time() - t:.1f} s, mean {total.mean() / S['hold']:.6f}", flush=True)
else:
    ms, total = [], 0.
    for k in range(min(n, S.get("frames", n))):
        device.wait(); t = time.perf_counter(); T.clock.frame = k
        if sub > 1: g.get_pass("A").reset()
        for _ in range(sub): T.frame()
        device.wait(); ms.append(1e3 * (time.perf_counter() - t))
        if k in S["save"]: write(k, image())
        if k >= S.get("mean_from", 1 << 30): total = total + np.nan_to_num(image(), posinf=0., neginf=0.)
    if "mean_from" in S: write(0, total / (len(ms) - S["mean_from"]))
    (out / "frames.csv").write_text("frame,wall_ms\n" + "".join(f"{i},{x:.4f}\n" for i, x in enumerate(ms))); print(f"{len(ms)} frames, median of the last 48: {np.median(ms[-48:]):.2f} ms", flush=True)
(out / "done.json").write_text(json.dumps(S)); sys.stdout.flush(); os._exit(0)
