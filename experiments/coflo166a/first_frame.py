"""first_frame.py MODE OUT ARM ORDER [SPP [stay]]: worklog 166A: LR3 (the scene of worklogs 163 and 166: scene_lr3_shelf.xml, carrier and generator of results/coflo140d/shelf; 640 x 360, the generator, no Reconstructor) when a
thing that stood begins to move. With the lamp's light kept (the default since worklog 166) the light past the shapes that stand is then gathered again (StandingLight: 8 passes at once, one more a build up to 64).

  ARM     kept (the default) | anew (sky=None: every point asks the lamp at every build) | anew1 (sky=None, seed=1 of the renderer) | guarded (kept, with a trial patched in from outside: the kept rays skip
          patches that have no ray to ask; for the lamp, with which the default stops: see the worklog)
  ORDER   the things that begin to move, one after the other, joined by commas: sofa (a centimetre a frame along z, 12 steps and back to the first), table (turns by 2 degrees a frame, 12 steps), lamp (the sphere that is the
          room's only light: a centimetre a frame along x, 12 steps). A thing that has had its turn stands again where the scene has it; it stays a moving shape for the renderer.
  MODE    time: all stands for 80 builds (the light is gathered), then every thing for 80 frames, each timed from the edit to the idle device (place, update(view), image at SPP samples); steps of the first and of the later
          builds. One first frame a thing a process: that is why every order and number of samples is a process of its own.
          look: the same run without a clock. At frames 1, 2, 8, 32, 70 of every thing: the image without camera noise (16 x 16 samples, the same numbers of the camera in every arm) and the source state asked once
          more (flux a patch and a direction bin; as experiments/coflo166/same_light.py, with the chains' unread patches). An asking more is a pass more of the gathering: the passes at each are in OUT.json.
          With ARM anew: the state as the mean of 24 askings with other numbers, and each of them (what one asking is off by).
  stay    a thing that has had its turn stays where its last frame left it (step 8 of its motion) in place of going back to where the scene has it: so nothing but the new thing changes its place in the
          first frame of the next thing."""
import json, os, sys, time
from pathlib import Path
M = "C:/Projects/ReST-GI"
os.environ.setdefault("COFLO140_LR3", "C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml"); os.environ.setdefault("COFLO140C_KEPT", f"{M}/results/coflo140d/shelf")
from first import ROOT, helper, device_gb                               # (first: the package coflo of this working tree)
helper("coflo140", "coflo140c")
from scene import *                                                     # noqa: E402,F401,F403
import generators as G                                                  # noqa: E402
MODE, OUT, ARM, ORDER = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4].split(","); SPP = int(sys.argv[5]) if len(sys.argv) > 5 else 4; STAY, had = len(sys.argv) > 6 and sys.argv[6] == "stay", []
HOW = dict(kept={}, guarded={}, anew=dict(sky=None), anew1=dict(sky=None, seed=1))[ARM]; LOOK, FINE, ASKED = (1, 2, 8, 32, 70), [1000 + 7 * j for j in range(16)], 24
assert Path(sys.modules["coflo"].__file__).resolve().is_relative_to(ROOT)
s = Scene("lr3").compile(); s.place({}); G.bodies(s.objects); sync, now = torch.cuda.synchronize, time.perf_counter
model = G.load(f"{M}/results/coflo140d/shelf/generator.pt")[0].requires_grad_(False); W, H = s.adapter.resolution
lamp = [x.id() for x in s.adapter.mitsuba_scene.shapes() if x.is_emitter()]; assert len(lamp) == 1, lamp
rest = {n: np.eye(4) for d in MOVES["lr3"]["groups"].values() for n in d["shapes"]}                 # (the lamp is named to the adapter only from its turn on: it is to stand until then)


def place(thing=None, k=0, mitsuba=False):
    """The thing at step k of its motion (1 to 12, then again from 1); everything else where the scene has it."""
    poses, j = dict(rest), 1 + (k - 1) % 12
    for what, at in [*((q, 1 + 79 % 12) for q in had if STAY and q != thing), (thing, j)]:
        if what == "sofa": poses.update(s.poses({"sofa": ([0, 0, -.01 * at], 0.)}))
        if what == "table": poses.update(s.poses({"table": ([0, 0, 0], 2. * at)}))
    if thing == "lamp": rest[lamp[0]] = np.eye(4); poses[lamp[0]] = np.array([[1, 0, 0, .01 * j], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
    s.adapter.place(s.carrier, poses, mitsuba=mitsuba)


if ARM == "guarded":                                                    # a trial from outside, nothing of coflo/ is changed: the kept rays skip a kind of patches that has no ray to ask (no emitter stands)
    from coflo.transport import kept_rays
    _find = kept_rays.KeptRays._find
    kept_rays.KeptRays._find = lambda self, kinds, seed, light, rays, lamps: _find(self, [k for k in kinds if k[1] + k[2] > 0], seed, light, rays, lamps)
place(mitsuba=True)
r = FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), clusters=True, reconstructor=None, **HOW); p = r.points
passes = lambda: None if p.standing is None else int(p.standing.count)
row = dict(mode=MODE, arm=ARM, order=ORDER, stay=STAY, spp=SPP, patches=int(s.carrier.NP), lamp=lamp[0], two_parts=p.sky is not None, standing=p.standing is not None, points_a_build=int(sum((p.side // k) ** 2 for k in p.step)), points=int(s.carrier.NP) * int(p.cells),
           coflo=str(Path(sys.modules["coflo"].__file__).resolve()), phases={})
say(MODE, ARM, ORDER, f"{SPP} sample(s) | two parts:", row["two_parts"], "| standing light:", row["standing"], "| points a build", row["points_a_build"], "of", row["points"], "| the lamp:", lamp[0], "|", r.unmapped or "-")
moving = lambda: [str(r.tracer.shape_ids[q]) for q in r.tracer.loose]


def frame(thing, k):
    """(ms from the edit to the idle device, the seconds of the build's steps)."""
    sync(); a = now(); place(thing, k); sec = r.update(view=dict(spp=SPP, seed=5)); r.image(SPP, 5); sync()
    return 1e3 * (now() - a), sec


def state(seed):
    """[NP, NB] (host, float64): the flux that the source state of one asking has on every patch and direction bin."""
    m = p.add(r.adapter, r.states.incident(moments=True), seed, None if r.chains is None else r.chains.patches).moments.view(s.carrier.NP, -1, 5, 3).double().sum(3)
    return m[:, :, 0].cpu()


ms = [frame(None, 0)[0] for _ in range(80)]
row["rest"] = dict(ms=float(np.median(ms[40:])), first=ms[0], passes=passes(), moving=moving())
say(f"all stands: {row['rest']['ms']:.1f} ms a frame (median of the last 40 of 80); passes {passes()}; moving shapes: {len(moving())}")
images, states = {}, {}
def run(thing, e):
    for k in range(1, 81):
        if MODE == "time":
            t, sec = frame(thing, k); e["ms"].append(t); e["passes"].append(passes())
            if k in (1, 2, 80): e[f"steps_{k}"] = {q: round(1e3 * float(v), 2) for q, v in dict(sec).items()}
        else:
            place(thing, k); r.update(); e["passes"].append(passes())
            if k in LOOK:
                images[f"{thing}_{k}"] = (sum(r.image(16, q)[0].double() for q in FINE) / len(FINE)).cpu().numpy().reshape(H, W, 3).astype(np.float32)
                if ARM in ("kept", "guarded"):
                    states[f"{thing}_{k}"] = state(999).numpy().astype(np.float32); e["look"][k] = dict(image_passes=e["passes"][-1], state_passes=passes())
                elif ARM == "anew":
                    st = torch.stack([state(2000 + 13 * q) for q in range(ASKED)]); states[f"{thing}_{k}"], states[f"{thing}_{k}|bins"] = st.sum(2).numpy().astype(np.float32), st.mean(0).numpy().astype(np.float32)   # every asking by patch; their mean by patch and bin


for thing in ORDER:
    e = row["phases"][thing] = dict(ms=[], passes=[], look={})
    try:
        run(thing, e)
    except Exception as x:                                              # (the renderer stopped: said, and the run ends here with what it has)
        import traceback
        e["error"] = dict(frame=len(e["passes"]) + 1, kind=type(x).__name__, text=str(x)[:300], where=[f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(x.__traceback__)[-4:]])
        say(f"{ARM}, {thing} begins to move: THE RENDERER STOPS at frame {e['error']['frame']}: {e['error']['kind']}: {e['error']['text']} | {e['error']['where']}")
        json.dump(row, open(OUT.with_suffix(".json"), "w"), indent=1); break
    e["moving"] = moving(); had.append(thing)
    if MODE == "time":
        t = e["ms"]; e.update(first=t[0], gathering=float(np.median(t[1:56])), settled=float(np.median(t[60:])), slowest_later=float(np.max(t[1:])))
        say(f"{ARM}, {thing} begins to move ({SPP} sample(s)): first frame {t[0]:.1f} ms, second {t[1]:.1f}, frames 2 to 56 median {e['gathering']:.1f}, frames 61 to 80 median {e['settled']:.1f}; passes after frame 1: {e['passes'][0]}, at the end {e['passes'][-1]}; moving shapes {len(e['moving'])}")
        say("   steps of the first build:", e["steps_1"]); say("   steps of the 80th:", e["steps_80"])
    else:
        say(f"{ARM}, {thing}: looked at frames {LOOK}; passes {[e['passes'][k - 1] for k in LOOK]}", e["look"])
    row["memory"] = dict(card_now=device_gb()[0], torch_allocated=torch.cuda.max_memory_allocated() / 1e9, torch_reserved=torch.cuda.max_memory_reserved() / 1e9)
    json.dump(row, open(OUT.with_suffix(".json"), "w"), indent=1)
if MODE == "look":
    np.savez_compressed(OUT.with_suffix(".npz"), **images)
    if states: np.savez_compressed(str(OUT) + "_states.npz", stands=(~(s.objects["sofa"] | s.objects["table"])).cpu().numpy(), sofa=s.objects["sofa"].cpu().numpy(), table=s.objects["table"].cpu().numpy(), **states)
say(f"memory: torch allocated at most {row['memory']['torch_allocated']:.2f} GB, reserved {row['memory']['torch_reserved']:.2f} GB")
sys.stdout.flush(); os._exit(0)
