"""times.py OUT.json [TOLERANCE..]: worklog 175: what the tolerance of KeptFactors costs in motion, on the scene of REUSE_SCENE, with the renderer as it is (FirstHitRenderer.factors is KeptFactors itself; only its
``tolerance`` is set here; no Reconstructor). This is the runtime side; which factors hold is reuse.py's.

The motion (lib175.motion): LR3: sofa and table at once inside their trained ranges, 96 frames a round; the Spaceship: the measured motion of experiments/coflo158/ship.py, 48 frames a round. For every tolerance, after all
factors were made at the rest pose and one round of warming up: the time of a frame from the edit to the idle device (place + update(view=) + image) at 4 samples and at 1, medians over a round; the share of the patches
whose c and a a frame makes again; the steps of a build one after the other (update() without a view); peak memory. Default arms: 0.1, 0.025, 0.05, 0.2, 0.4, 0 (every changed patch made again), 1e9 (none ever again:
what is left of a frame when the factor step makes nothing), and 0.1 once more (what two measurements differ by).

Then the factor step alone, at one pose, the device idle before and after: the tokens; Q and P of all patches; c and a of 1 %, 10 % and all of the patches; putting E together from the factors (incident)."""
import json, sys
from lib175 import *                                                    # noqa: F401,F403
from coflo.transport.kept_factors import _by_tensor_cores              # noqa: E402
ALONE = bool(os.environ.get("TIMES_ALONE")) and os.path.isfile(sys.argv[1])      # TIMES_ALONE: the arms of an earlier run of this file are kept, only the factor step alone is timed
out = sys.argv[1]; ARMS = [] if ALONE else [float(x) for x in sys.argv[2:]] or [.1, .025, .05, .2, .4, 0., 1e9, .1]; WARM = int(os.environ.get("TIMES_WARM", ROUND))
t0 = now(); torch.cuda.reset_peak_memory_stats(); place(REST, mitsuba=True); r = renderer(); kf = r.factors; rows = json.load(open(out))["arms"] if ALONE else []; r.update()
med = lambda v: float(np.median(v))
for tol in ARMS:
    kf.tolerance = float(tol); place(REST); kf.geometry = None; r.update()                       # (all factors made at the rest pose)
    for k in range(WARM): place(motion(k)); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
    row = dict(tolerance=tol)
    for spp in (4, 1):
        t, again = [], []
        for k in range(ROUND):
            wait(); a = now(); place(motion(k)); r.update(view=dict(spp=spp, seed=100 + k)); r.image(spp, 100 + k); wait(); t.append(1e3 * (now() - a)); again.append(int(kf.renewed))
        row[f"ms_{spp}"], row[f"slowest_{spp}"], row[f"mean_{spp}"] = med(t), float(np.max(t)), float(np.mean(t))
        row["again"], row["again_most"] = float(np.mean(again)) / NP, float(np.max(again)) / NP
    t, laps = [], []
    for k in range(ROUND):
        wait(); a = now(); place(motion(k)); sec = r.update(); wait(); t.append(1e3 * (now() - a)); laps.append(dict(sec))
    row["build_ms"], row["steps"] = med(t), {q: round(1e3 * med([v.get(q, 0.) for v in laps]), 3) for q in laps[-1]}
    row["gb"] = torch.cuda.max_memory_allocated() / 2 ** 30; rows.append(row)
    say(f"{SCENE} tolerance {tol:g}: frame {row['ms_4']:.2f} ms at 4 samples (mean {row['mean_4']:.2f}, slowest {row['slowest_4']:.1f}), {row['ms_1']:.2f} at 1; made again {100 * row['again']:.2f} % of the patches a frame (most {100 * row['again_most']:.1f}); "
        f"build alone {row['build_ms']:.2f} ms, steps {row['steps']}; torch {row['gb']:.1f} GB")
    json.dump(dict(scene=SCENE, patches=NP, round=ROUND, arms=rows), open(out, "w"), indent=1)
# the factor step alone
kf.tolerance = .1; place(motion(7)); r.update(); geo, src = inputs_now(r, 1); m = model


def timed(f, n=12):
    t = []
    for _ in range(n): wait(); a = now(); f(); wait(); t.append(1e3 * (now() - a))
    return med(t[2:])


def tokens():
    with _by_tensor_cores(): return m.tokens(geo)


token = tokens()


def small():
    with _by_tensor_cores(): Fn.softplus(m.head_Q(token)); Fn.softplus(m.head_P(token))


def makes(n):
    def f():
        with _by_tensor_cores():
            for at in kf._all[:n].split(kf.chunk): kf._make(token, geo, at)
    return f


alone = dict(tokens=timed(tokens), Q_and_P=timed(small), **{f"c_and_a_of_{n}": timed(makes(n), 6) for n in (max(1, NP // 100), NP // 10, NP)}, incident=timed(lambda: kf.incident(geo, src)))
say(f"{SCENE} the factor step alone (ms): {alone}")
json.dump(dict(scene=SCENE, patches=NP, round=ROUND, arms=rows, alone=alone, seconds=now() - t0), open(out, "w"), indent=1); sys.stdout.flush(); os._exit(0)
