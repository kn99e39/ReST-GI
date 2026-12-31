"""against.py network.pt|none [out.json]: worklog 162: as experiments/coflo158/against.py, for the scene THREE_SCENE of three.py: the Spaceship in motion with its Reconstructor beside the reference point (C:/Projects/NRC_Scenes, runs/baseline.json): the time of a frame from the edit to the idle device (medians over 48 frames, nothing
awaited inside), and the images at frames 0, 16 and 32 against 32,768 path-traced samples, as they are and through the Reconstructor; for several numbers of samples. COFLO158_BUDGET and COFLO158_GENERATOR as in ship.py."""
import sys, time
from three import *                                                     # noqa: F401,F403  (first)
import three
from ship import *                                                      # noqa: F401,F403,E402
s = Three(SCENE).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[1]); r.update(); truth, rows = three.references(SCENE), []
for k in range(70): s.place(path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
images = {}
for spp in (1, 4, 6, 8, 12, 16):
    t = []
    for k in range(-6, 48):
        s.place(path_of(k % 48)); torch.cuda.synchronize(); a = time.perf_counter(); s.place(path_of((k + 1) % 48)); r.update(view=dict(spp=spp, seed=k + 60)); x = r.image(spp, k + 60)[0]; torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
        s.place(path_of((k + 1) % 48))
    t, e, raw = t[6:], [], []
    for k in truth:
        s.place(path_of(k)); r.update(); x, p = r.image(spp, 900 + k); images[f"{spp}_{k}"] = x.float().cpu().numpy().reshape(360, 640, 3); assert p["reconstructed"]
        e.append(errors(images[f"{spp}_{k}"].astype(np.float64), truth[k])); raw.append(errors(r.image(spp, 900 + k, reconstructor=None)[0].cpu().numpy().reshape(360, 640, 3), truth[k]))
    mean = lambda e: {q: float(np.mean([v[q] for v in e])) for q in e[0]}
    rows.append(dict(spp=spp, ms=float(np.median(t)), slowest=float(np.max(t)), raw=mean(raw), reconstructed=mean(e), frames=[v["psnr"] for v in e]))
    print(f"{spp:2d} samples: {rows[-1]['ms']:.1f} ms (slowest {rows[-1]['slowest']:.1f}); as it is {rows[-1]['raw']['psnr']:.2f} dB, with the Reconstructor {rows[-1]['reconstructed']['psnr']:.2f} dB ({', '.join(f'{v:.2f}' for v in rows[-1]['frames'])}), light {rows[-1]['reconstructed']['light']:.1f} %", flush=True)
if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(dict(budget=BUDGET, patches=int(s.carrier.NP), rows=rows), indent=1)); np.savez(Path(sys.argv[2]).with_suffix(".npz"), **images)
say("end"); os._exit(0)
