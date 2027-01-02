"""lego_light.py ARM OUT [SHARE [short]]: worklog 166A: Lego (an area light, no environment; experiments/coflo159/lego.py, the partition in force, no generator, no Reconstructor) with the light of its lamp kept, which is the default since
worklog 166, against every point asked anew at every build (sky=None). One arm a process (a second renderer does not find the charts' tables that Lego.lean has sent to the host):

  kept    FirstHitRenderer as it is by default (sky="auto")
  anew    sky=None
  anew1   sky=None, seed=1 of the renderer: what two askings differ by
  every   kept, at every point of every patch (DirectSource.step = 1) in place of a build's share of them: which part of what kept differs by is the share of the points

The run, the same in every arm: the model placed at frame 0 of its motion (it rises by 0.15 and turns by 30 degrees; its base stands), the renderer made; the first build and its image; the builds of frames 0, 16, 32 (the
second to fourth build); 80 frames in motion, each timed (4 samples); frames 0, 16, 32 again; then the time of a frame in motion: 48 frames at 4 samples and 48 at 1 sample (from the edit to the idle device, the camera's
rays beside the build), 24 builds with the steps one after the other, and 12 frames as experiments/coflo159/fast_lego.py times them.
Images: 16 x 16 samples with the same numbers of the camera in every arm (OUT.npz: first_0, early_F, settled_F), and 8 x 4 samples as fast_lego.py has them (as159_F). OUT.json: times, memory, passes."""
import gc, json, os, sys, time
from pathlib import Path
if len(sys.argv) > 3: os.environ["COFLO159_DEVICE"] = sys.argv[3]       # the share of the card that torch may take (lego.py: .75 by itself; first.py of this folder: .85, the bound of this PC)
from first import ROOT, helper, device_gb                               # (first: the package coflo of this working tree)
helper("coflo159")
import lego as L                                                        # noqa: E402
from lego import Lego, path_of, say                                     # noqa: E402
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402
ARM, OUT, SHORT = sys.argv[1], Path(sys.argv[2]), len(sys.argv) > 4; HOW = dict(kept={}, every={}, anew=dict(sky=None), anew1=dict(sky=None, seed=1))[ARM]
SIZE, FRAMES, FINE, AS159 = 512, (0, 16, 32), [1000 + 7 * j for j in range(16)], range(50, 58)
sync, now = torch.cuda.synchronize, time.perf_counter
row, images = dict(arm=ARM, fits=True, share=float(os.environ["COFLO159_DEVICE"]), coflo=str(Path(sys.modules["coflo"].__file__).resolve())), {}


def write():
    row["memory"] = dict(card_now=device_gb()[0], torch_allocated=torch.cuda.max_memory_allocated() / 1e9, torch_reserved=torch.cuda.max_memory_reserved() / 1e9, bound=row["share"] * torch.cuda.mem_get_info()[1] / 1e9)
    json.dump(row, open(OUT.with_suffix(".json"), "w"), indent=1)
    if images: np.savez_compressed(OUT.with_suffix(".npz"), **images)


try:
    s = Lego(SIZE).compile(); parts = [s.medium(), *s.glass()]
    s.place(path_of(0), mitsuba=True)
    r = s.renderer(None, parts, chains=dict(count=1 << 20), reconstructor=None, **HOW); s.lean()
    p = r.points
    if ARM == "every": p.step = np.ones_like(p.step)                   # (as experiments/coflo166/image_check.py: every point of every patch, also of those that move)
    passes = lambda: None if getattr(p, "standing", None) is None else int(p.standing.count)
    row.update(patches=int(s.carrier.NP), two_parts=p.sky is not None, has_sky=None if p.sky is None else bool(p.sky.has_sky), standing=p.standing is not None, unmapped=r.unmapped,
               points_a_build=int(sum((p.side // k) ** 2 for k in p.step)), points=int(s.carrier.NP) * int(p.cells), loose=[str(r.tracer.shape_ids[q]) for q in r.tracer.loose], setup_gb=torch.cuda.max_memory_allocated() / 1e9)
    say(ARM, "| two parts:", row["two_parts"], "| a sky:", row["has_sky"], "| standing light:", row["standing"], "| points a build", row["points_a_build"], "of", row["points"], "| moving shapes:", len(row["loose"]), "|", r.unmapped or "-")
    shot = lambda seeds, spp: (sum(r.image(spp, k)[0].double() for k in seeds) / len(seeds)).cpu().numpy().reshape(SIZE, SIZE, 3).astype(np.float32)

    def frame(k, spp=4, seed=50):
        """One frame in motion, from the edit to the idle device: ms."""
        sync(); a = now(); s.place(path_of(k)); r.update(view=dict(spp=spp, seed=seed)); r.image(spp, seed); sync()
        return 1e3 * (now() - a)

    sync(); a = now(); r.update(); r.image(4, 50); sync(); row["first_build_ms"] = 1e3 * (now() - a); row["first_passes"] = passes()
    images["first_0"], images["as159_first_0"] = shot(FINE, 16), shot(AS159, 4)
    say(f"first build and image {row['first_build_ms']:.0f} ms (with what is made once); passes of the light that stands: {row['first_passes']}")
    row["early_passes"] = {}
    for f in FRAMES:
        s.place(path_of(f)); r.update(); row["early_passes"][f] = passes(); images[f"early_{f}"] = shot(FINE, 16)
    write()
    if SHORT:                                                           # (only whether it fits: twelve frames in motion, and the end)
        row["motion"] = [dict(frame=k, ms=frame(k), passes=passes()) for k in range(12)]; raise StopIteration
    row["motion"] = [dict(frame=k % 48, ms=frame(k % 48), passes=passes()) for k in range(80)]
    m = [e["ms"] for e in row["motion"]]
    say(f"80 frames in motion at 4 samples: first {m[0]:.1f} ms, frames 2 to 12 median {np.median(m[1:12]):.1f}, 13 to 50 {np.median(m[12:50]):.1f}, 51 to 80 {np.median(m[50:]):.1f}; passes at the end {passes()}")
    for f in FRAMES:
        s.place(path_of(f)); r.update(); images[f"settled_{f}"], images[f"as159_{f}"] = shot(FINE, 16), shot(AS159, 4)
    write()
    row["times"] = {}
    for spp in (4, 1):
        for k in range(12): frame(k, spp)
        t = [frame(k % 48, spp) for k in range(12, 60)]
        row["times"][spp] = dict(ms=float(np.median(t)), slowest=float(np.max(t)), quartiles=[float(np.percentile(t, q)) for q in (25, 75)], halves=[float(np.median(t[:24])), float(np.median(t[24:]))])
        say(f"{ARM}: frame in motion at {spp} sample(s): {row['times'][spp]['ms']:.1f} ms (quartiles {row['times'][spp]['quartiles'][0]:.1f} to {row['times'][spp]['quartiles'][1]:.1f}, the two halves {row['times'][spp]['halves']}, slowest {row['times'][spp]['slowest']:.1f})")
    laps = []
    for k in range(24): s.place(path_of(k)); laps.append(dict(r.update()))
    row["steps"] = {q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 2) for q in laps[-1]}
    say("steps of a build, one after the other, ms:", row["steps"])
    t = []
    for k in range(12, 24):                                             # as fast_lego.py: the state, then the camera, one after the other
        s.place(path_of(k - 1)); r.update(); r.image(4, 50); sync(); a = now(); s.place(path_of(k)); r.update(); b = now(); r.image(4, 50); sync(); t.append((1e3 * (b - a), 1e3 * (now() - b), 1e3 * (now() - a)))
    row["as159_ms"] = dict(zip(("state", "camera", "total"), (float(np.median([x[j] for x in t])) for j in range(3))))
    say("as fast_lego.py times it (12 frames):", row["as159_ms"])
    if p.standing is not None:
        row.update(kept_mb=(p.standing.nbytes() + p._kept.nbytes()) / 2 ** 20, passes=passes(), near=p._kept.near, stopped=p._kept.stopped, rays_kept=getattr(p._kept, "count", 0))
        say(f"kept: {row['kept_mb']:.0f} MB, {row['rays_kept']} rays, near a moving shape's box {row['near']}, stopped {row['stopped']}")
except StopIteration:
    say("short run: it fits; 12 frames in motion, median", float(np.median([e["ms"] for e in row["motion"]])), "ms")
except torch.OutOfMemoryError as e:
    import traceback
    row.update(fits=False, error=str(e)[:400], where=[f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)[-6:]]); say("DOES NOT FIT:", str(e)[:300], "|", row["where"])
write()
say(f"memory: torch allocated at most {row['memory']['torch_allocated']:.2f} GB, reserved at most {row['memory']['torch_reserved']:.2f} GB of a bound of {row['memory']['bound']:.2f}; the card now {row['memory']['card_now']:.1f} GB in use")
sys.stdout.flush(); os._exit(0)
