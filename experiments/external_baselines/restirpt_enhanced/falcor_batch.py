"""falcor_batch.py: many runs of ReSTIR PT Enhanced on one scene in one process, for making its shaders takes longer than a run.

    falcor_batch.sh <root> <plan.jsonl> <scene> [kind ..]          the open entries of the plan (program "falcor") for the scene, in the order of the plan

Every setting and number of samples gets a render graph of its own; all are made and run for three frames first, so that no measured frame makes shaders. Runs of the kinds that count time (choose_restir_time, time) wait until <root>/go_<scene> exists: then this process is alone. All motions lie one after another in one animation; a run is its 240 poses,
the first 192 for the history to forget the run before it. Wall clock of a frame: from setting the pose to the idle device. Files as bench.py leaves them."""
import json, os, sys, time
from pathlib import Path
import numpy as np
root, plan, scene, kinds = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]; HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "benchmark")); os.environ["BENCH_ROOT"] = str(root)
from bench import card, others
E = [json.loads(l) for l in open(plan, encoding="utf8") if l.strip()]; E = [e for e in E if e["program"] == "falcor" and e["scene"] == scene and (not kinds or e["kind"] in kinds) and not (root / "runs" / e["id"] / "meta.json").exists()]
if not E: print("nothing to do", flush=True); os._exit(0)
folder = root / "media_falcor" / scene; info = json.loads((folder / "scene.json").read_text()); w, h = info["size"]; FPS = 60; files = list(dict.fromkeys(e["poses"] for e in E)); P = [np.loadtxt(root / "poses" / f, ndmin=2) for f in files]; start = dict(zip(files, np.cumsum([0] + [len(p) for p in P[:-1]]).tolist())); length = {f: len(p) for f, p in zip(files, P)}
allposes = root / f"poses_falcor_{scene}_{os.getpid()}.txt"; np.savetxt(allposes, np.concatenate(P), fmt="%.12g"); os.environ["FALCOR_BENCH"] = json.dumps(dict(folder=folder.as_posix(), poses=allposes.as_posix(), camera="own", fps=FPS)); os.environ["FALCOR_BENCH_SEED"] = "0"
import falcor
falcor.Logger.verbosity = falcor.Logger.Level.Error
say = lambda *x: print(time.strftime("%T"), scene, *x, flush=True)
device = falcor.Device(type=falcor.DeviceType.D3D12, gpu=0, enable_debug_layer=False); T = falcor.Testbed(width=w, height=h, create_window=False, device=device); T.show_ui = False; T.load_scene(str(HERE / "scene.pyscene")); T.clock.framerate = FPS; T.clock.pause(); allposes.unlink()


def beside_me(): return [x for x in others() if not x.startswith(f"{os.getpid()},") and not any((q / f"idle_{x.split(',')[0]}").exists() for q in (root, root.parent, root / "lr3m"))]


def key(e): return json.dumps([e["spp"], bool(e.get("sub")), e["falcor"], e["depth"]], sort_keys=True)


def graph(e):
    B, sub = e["depth"] - 1, e["spp"] if e.get("sub") else 1; spp = 1 if e.get("sub") else e["spp"]; pattern = e["falcor"]["pattern"]; pattern = "Box" if pattern == "Tent" and scene == "lr3" else pattern; g = T.create_render_graph(f"g{len(G)}")
    g.create_pass("V", "VBufferRT", dict(samplePattern=pattern, sampleCount=0 if pattern != "Center" else 1, useAlphaTest=False))
    g.create_pass("P", "PathTracer", dict(samplesPerPixel=spp, maxSurfaceBounces=B, maxDiffuseBounces=B, maxSpecularBounces=B, maxTransmissionBounces=B, useRussianRoulette=False, emissiveSampler="Power", tracePassMode="MinimalPayload", useReSTIRPT=True) | e["falcor"]["options"])
    for a, b in (("V.vbuffer", "P.vbuffer"), ("V.viewW", "P.viewW"), ("V.mvec", "P.mvec")): g.add_edge(a, b)
    last = "P.color"
    if sub > 1: g.create_pass("A", "AccumulatePass", dict(enabled=True, precisionMode="Single", autoReset=False)); g.add_edge("P.color", "A.input"); last = "A.output"
    g.mark_output(last); return g, sub, last


def frame(g, sub, k):
    T.clock.frame = k
    if sub > 1: g.get_pass("A").reset()
    for _ in range(sub): T.frame()
    device.wait()


def look(camera): c = info["cameras"][camera]; q = T.scene.camera; q.position, q.target, q.up = falcor.float3(*c["position"]), falcor.float3(*c["target"]), falcor.float3(*c["up"])


G = {}
for e in E:
    if key(e) in G: continue
    t = time.time(); G[key(e)] = g, sub, last = graph(e); T.render_graph = g
    for k in range(3): frame(g, sub, k)
    say(f"graph {len(G)}: {e.get('setting')}, {e['spp']} samples, {time.time() - t:.1f} s, card {card()['memory.used']} MiB")
TIMED = ("time", "choose_restir_time"); waited = False
for i, e in enumerate(E):
    if e["kind"] in TIMED and not waited:
        idle = root / f"idle_{os.getpid()}"; idle.touch(); say("ready to be timed")          # (while it waits it computes nothing: the others do not count it)
        while not (root / f"go_{scene}").exists(): time.sleep(1)
        idle.unlink(); waited = True
    out = root / "runs" / e["id"]; out.mkdir(parents=True, exist_ok=True); g, sub, last = G[key(e)]; T.render_graph = g; look(e["camera"]); os.environ["FALCOR_BENCH_SEED"] = str(100_003 * e["seed"]); save = {int(x) for x in e["save"].split(",")} if e["save"] else set(); ms, before, t0 = [], card(), time.time(); beside = beside_me()
    for k in range(length[e["poses"]]):
        device.wait(); t = time.perf_counter(); frame(g, sub, start[e["poses"]] + k); ms.append(1e3 * (time.perf_counter() - t))
        if k in save: x = np.asarray(g.get_output(last).to_numpy()).reshape(h, w, -1)[..., :3]; np.concatenate([x, np.ones((h, w, 1), x.dtype)], 2).astype(np.float32).tofile(out / f"frame_{k:05d}.f32")
    (out / "frames.csv").write_text("frame,wall_ms\n" + "".join(f"{n},{x:.4f}\n" for n, x in enumerate(ms))); beside += beside_me()
    (out / "meta.json").write_text(json.dumps(dict(entry=e, command=sys.argv, exit=0, seconds=round(time.time() - t0, 2), before=before, after=card(), alone=not beside if e["kind"] in TIMED else True, beside=beside), indent=1)); say(f"{i + 1}/{len(E)} {e['id']}: {np.median(ms[-48:]):.2f} ms" + (" NOT ALONE" if beside and e["kind"] in TIMED else ""))
say("done"); os._exit(0)
