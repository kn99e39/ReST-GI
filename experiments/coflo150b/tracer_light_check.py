"""tracer_light_check.py <out.json> [parts ..] [key=value ..]: the delta chains and the source state of the Dining Room asked by kernels on the kernel scene
(coflo.physical.scene_kernel; DeltaChains and DirectSource with ``scene``) against the former path through Mitsuba, on the Room and the renderer of profile_moving.py.

    source      the source state from points, both ways: the flux that every patch receives, the flat rows, the rows with direction, the numbers of the lobes and the
                bin moments; relative L2 of the kernels against Mitsuba, beside the same between two seeds of Mitsuba (other points on the emitters)
    chains      the chains, both ways, ``seeds`` seeds each from the same start points: arrivals, flux through one event and through more (means, standard errors), the
                flux per receiving patch and the maps' irradiance read at 4 x 4 points a patch (relative L2 against the noise between seeds of the former way), the
                flux through more events by the surface that receives it, the pilot
    events      the chains by the number of their events, both ways, ``seeds`` seeds each (many: no maps are made) with one allocation of the start points: the
                arrivals and their flux through one event and through more, seed by seed (the difference of a seed's two traces, its standard error over the seeds
                and over blocks of seeds), the flux through more events cut at the 99th percentile of Mitsuba's first trace, its mean logarithm, its quantiles;
                the same by the surface that the chain starts on and by the surface that receives
    times       trace() and add() both ways, awaited as a whole (medians), and their steps awaited one by one; incident(); device memory
    walk        the kernels' walk taken apart: the start points with their light alone, the chains without the address of the arrivals, all of it; and the address
                of the arrivals step by step (finding them, bringing those of a triangle together, the launch that addresses them)
    moving      add() and trace() both ways after every edit of the moving room, each awaited, with their steps: what an edit of the poses costs them
    frame       frames of the moving room as profile_moving.py runs them (edit, state build, image, each awaited), with and without the kernel scene;
                apart=1: also with the kernel scene for the chains alone and for the source state alone

    small=0.04  the economy of the small patches (the second arm);  moved=7  the five groups stand at frame 7 of 40 (default 0: the poses of the scene's file);
    seeds=6;  frames=16

Run through results/coflo150a/dining.sh (alone on the GPU, memory bounded). Without parts: source chains times."""
import collections
import contextlib
import json
import math
import sys
import time

import dining                                                           # first
import drjit as dr
import mitsuba as mi
import numpy as np
import torch
import coflo.geometry.mesh_address as MA
import coflo.transport.split_states as SS
from coflo.physical import scene_kernel as sk
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of
from train import DEFAULTS

out_path = sys.argv[1]
parts = {x for x in sys.argv[2:] if "=" not in x} or {"source", "chains", "times"}
P = dict(dict(small=None, moved=0, seeds=6, frames=16, apart=0), **{k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:] if "=" in s)})
said, wait = dict(settings=P, parts=sorted(parts)), torch.cuda.synchronize


def say(key, text, **numbers):
    said[key] = numbers
    print(f"[{key}] {text}", flush=True)


def save():
    json.dump(said, open(out_path, "w", encoding="utf8"), indent=1)


t0 = time.time()
room = dining.Room(512, 512, DEFAULTS["patch_size"], DEFAULTS["budget"], log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=DEFAULTS["links"], rays=DEFAULTS["rays"], factors=.1, small=P["small"], reconstructor=None)
a, car, chains, points, states = room.adapter, room.carrier, R.chains, R.points, R.states
t1 = time.time()
ok, why = sk.supported(a)
if not ok:
    say("gate", f"not supported: {why}", supported=False, why=why)
    save()
    dining.end(1)
ks = sk.KernelScene(a, car, loose=sorted({name for names, _, _ in dining.moves() for name in names}))
if P["moved"]:
    room.place(path_of(int(P["moved"]), 40))
wait()
split = states.split
say("room", f"room and renderer {t1 - t0:.1f} s, kernel scene {time.time() - t1:.1f} s; {car.NP} patches, {len(chains.patches)} on chain surfaces, {chains.count:,} start points, chains of at most {chains.events} events;"
    f" flat {len(split.flat_patches)}, with direction {len(split.full_patches)}, lobed {len(split.lobed_patches)}; small={P['small']}; moved={P['moved']}",
    patches=int(car.NP), chain_patches=len(chains.patches), starts=chains.count, flat=len(split.flat_patches), full=len(split.full_patches), lobed=len(split.lobed_patches), setup=t1 - t0)


def use(scene):
    chains.scene = points.scene = scene


def l2(x, y, chunk=1 << 22):
    """|x - y| / |y| in double precision, some at a time (a state of the room does not fit a second time)."""
    x, y, above, below = x.reshape(-1), y.reshape(-1), 0., 0.
    for k in range(0, len(x), chunk):
        u, v = x[k:k + chunk].double(), y[k:k + chunk].double()
        above, below = above + float(((u - v) ** 2).sum()), below + float((v ** 2).sum())
    return math.sqrt(above / max(below, 1e-300))


def timed(work, times=11, warm=3):
    """The median time of ``work`` in milliseconds, each run awaited."""
    took = []
    for k in range(warm + times):
        wait(); t = time.perf_counter(); work(); wait()
        took.append(1e3 * (time.perf_counter() - t))
    return float(np.median(took[warm:]))


# ---------------------------------------------------------------------------------------------------- the source state
def source(scene, seed):
    use(scene)
    field = states.incident(moments=True)
    points.add(a, field, seed, chains.patches)
    return field


def tensors(field):
    out = dict(received=field.received, flat=field.flat, moments=field.moments)
    if field.full is not None:
        out["with direction"] = field.full.values
    out.update({f"lobes {k} ({type(p.op).__name__}, {len(p)} patches)": z for k, (p, z) in enumerate(zip(split.parts, field.held))})
    return {k: v for k, v in out.items() if v is not None and v.numel()}


received = None
if parts & {"source", "chains", "times", "events"}:
    first = source(None, R.seed)
    received = first.received.clone()
if "source" in parts:
    lit = lambda f: int((f.received > 0).sum())
    total, lit_first, megabytes = float(first.received.double().sum()), lit(first), sum(v.numel() * v.element_size() for v in tensors(first).values()) / 1e6
    rows = {}
    # two states at a time: Mitsuba's other seed and the kernels' against Mitsuba's, then the kernels' other seed against the kernels'
    for name, scene, seed in (("Mitsuba, another seed", None, R.seed + 1), ("kernels", ks, R.seed), ("kernels, another seed against the kernels'", ks, R.seed + 1)):
        other = source(scene, seed)
        rows[name] = dict({k: l2(v, tensors(first)[k]) for k, v in tensors(other).items()}, total=float(other.received.double().sum()), lit=lit(other))
        if name == "kernels":
            first = other
        del other
    print(f"[source] flux of all patches (RGB summed): Mitsuba {total:.6g} on {lit_first} patches; " + "; ".join(f"{k} {v['total']:.6g} on {v['lit']}" for k, v in rows.items()) + f"; a state holds {megabytes:.0f} MB")
    print("[source] relative L2 against Mitsuba's state of the renderer's seed (the last row: against the kernels' state of that seed)")
    for name, row in rows.items():
        print(f"    {name:44s} " + "  ".join(f"{k}: {v:.5f}" for k, v in row.items() if k not in ("total", "lit")))
    said["source"] = dict(rows, total=total, lit=lit_first, megabytes=megabytes)
    sys.stdout.flush()
if received is not None:
    del first


# ---------------------------------------------------------------------------------------------------- the chains
def read_maps(G=4):
    """The maps' irradiance at G x G points of every patch [NP x G x G, 3]."""
    lane = dr.arange(mi.UInt32, int(car.NP) * G * G)
    patch = lane // (G * G)
    cell = lane - patch * (G * G)
    E, _, has = chains.look_up(patch, (mi.Float(cell // G) + .5) / G, (mi.Float(cell - cell // G * G) + .5) / G, mi.Float(.5), mi.Bool(True))
    return torch.stack([dr.select(has, E[k], 0.).torch() for k in range(3)], -1).double()


def traced(scene, seed):
    use(scene)
    chains.trace(seed=seed, received=received)
    onto = chains._onto.double()
    by_surface = torch.zeros(len(car.specs), dtype=torch.float64, device=car.device).index_add_(0, car.patch_surface, onto[1].sum((1, 2)))
    return dict(arrivals=chains.arrivals, one=float(onto[0].sum()), more=float(onto[1].sum()), per=onto.sum((0, 2, 3)), maps=read_maps(), surfaces=by_surface.cpu().numpy())


if "chains" in parts:
    N = int(P["seeds"])
    left = []
    settle = chains._settle
    chains._settle = lambda rec: (left.append(int((rec["patch"] < 0).sum())), settle(rec))[1]
    old, new = [traced(None, s) for s in range(N)], [traced(ks, s) for s in range(N)]
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    err = lambda rows, key: float(np.std([r[key] for r in rows], ddof=1) / np.sqrt(len(rows)))
    numbers = {}
    for key, name in (("one", "flux through one event"), ("more", "flux through more events"), ("arrivals", "arrivals")):
        m, e = [mean(x, key) for x in (old, new)], [err(x, key) for x in (old, new)]
        z = (m[1] - m[0]) / max(float(np.hypot(*e)), 1e-300)
        numbers[key] = dict(mitsuba=m[0], mitsuba_error=e[0], kernels=m[1], kernels_error=e[1], z=z)
        print(f"[chains] {name}, {N} seeds: Mitsuba {m[0]:.6g} +- {e[0]:.3g}, kernels {m[1]:.6g} +- {e[1]:.3g} (difference {m[1] / m[0] - 1:+.3%}, {z:+.1f} standard errors)")
    half = lambda rows, key, k: torch.stack([r[key] for r in rows[k::2]]).mean(0)
    for r in old + new:
        r["mean"] = r["per"] / car.patch_area.double()
    for key, name in (("per", "flux per receiving patch"), ("mean", "mean irradiance per receiving patch"), ("maps", "the maps' irradiance at 16 points a patch")):
        d = dict(mitsuba_two_seeds=l2(old[1][key], old[0][key]), kernels_two_seeds=l2(new[1][key], new[0][key]), kernels_against_mitsuba_other_seed=l2(new[1][key], old[0][key]),
                 mitsuba_halves=l2(half(old, key, 1), half(old, key, 0)), kernels_halves=l2(half(new, key, 1), half(new, key, 0)), kernels_against_mitsuba_halves=l2(half(new, key, 1), half(old, key, 0)),
                 means=l2(torch.stack([r[key] for r in new]).mean(0), torch.stack([r[key] for r in old]).mean(0)))
        numbers[key] = d
        print(f"[chains] {name}, relative L2: one seed against another: Mitsuba {d['mitsuba_two_seeds']:.4f}, kernels {d['kernels_two_seeds']:.4f}, kernels against Mitsuba {d['kernels_against_mitsuba_other_seed']:.4f};"
              f" means of {N // 2} seeds against {N - N // 2} others: Mitsuba {d['mitsuba_halves']:.4f}, kernels {d['kernels_halves']:.4f}, kernels against Mitsuba {d['kernels_against_mitsuba_halves']:.4f};"
              f" means of all {N}: kernels against Mitsuba {d['means']:.4f}")
    by = [np.stack([r["surfaces"] for r in x]) for x in (old, new)]           # the flux through more events by the surface that receives it
    rows = []
    for i in np.argsort(-by[0].mean(0))[:10]:
        m, e = [float(x[:, i].mean()) for x in by], [float(x[:, i].std(ddof=1) / np.sqrt(N)) for x in by]
        rows.append(dict(surface=a.specs[i].shape_id, mitsuba=m[0], mitsuba_error=e[0], kernels=m[1], kernels_error=e[1], z=(m[1] - m[0]) / max(float(np.hypot(*e)), 1e-300)))
    numbers["more_by_surface"] = rows
    print("[chains] flux through more events by receiving surface, the ten that receive most: " + "; ".join(f"{r['surface']} {r['mitsuba']:.4g} +- {r['mitsuba_error']:.2g} / {r['kernels']:.4g} +- {r['kernels_error']:.2g} ({r['z']:+.1f})" for r in rows))
    receiving = [int((torch.stack([r["per"] for r in x]).sum(0) > 0).sum()) for x in (old, new)]
    print(f"[chains] patches that receive in any seed: Mitsuba {receiving[0]}, kernels {receiving[1]}; arrivals that the walk left to the carrier's charts, a trace: {left}")
    del old, new
    # the pilot
    pilots = {name: torch.stack([(use(scene), chains._pilot(s))[1].double() for s in range(N)]) for name, scene in (("mitsuba", None), ("kernels", ks))}
    tot = {k: (float(v.sum(1).mean()), float(v.sum(1).std() / np.sqrt(N))) for k, v in pilots.items()}
    pl = dict(total=tot, mitsuba_halves=l2(pilots["mitsuba"][1::2].mean(0), pilots["mitsuba"][::2].mean(0)), kernels_against_mitsuba_halves=l2(pilots["kernels"][1::2].mean(0), pilots["mitsuba"][::2].mean(0)),
              means=l2(pilots["kernels"].mean(0), pilots["mitsuba"].mean(0)))
    print(f"[chains] pilot (mean irradiance of the chain patches, summed): Mitsuba {tot['mitsuba'][0]:.6g} +- {tot['mitsuba'][1]:.3g}, kernels {tot['kernels'][0]:.6g} +- {tot['kernels'][1]:.3g}; per patch, relative L2 of the means of"
          f" {N // 2} seeds against {N - N // 2} others: Mitsuba {pl['mitsuba_halves']:.4f}, kernels against Mitsuba {pl['kernels_against_mitsuba_halves']:.4f}; of all {N}: {pl['means']:.4f}")
    chains._settle = settle
    said["chains"] = dict(numbers, receiving=receiving, left=left, pilot=pl)
    sys.stdout.flush()


# ---------------------------------------------------------------------------------------------------- the chains by the number of their events
if "events" in parts:
    N, S, NP, dev = int(P["seeds"]), len(car.specs), int(car.NP), car.device
    caught = []
    catch = lambda f: lambda *args, **kw: (caught.append(f(*args, **kw)), caught[-1])[1]
    own = {n: getattr(chains, n) for n in ("_pass", "_walk", "_reconstruct", "_keep")}
    chains._pass, chains._walk, chains._reconstruct, chains._keep = catch(own["_pass"]), catch(own["_walk"]), (lambda *args: None), (lambda *args: None)
    use(None)
    start = car.patch_surface[chains.patches[chains._rows(chains._allocate(0, received)[0]).long()].long()].long()      # the surface of every start point (the allocation follows ``received`` alone)

    def walked(scene, seed):
        """The arrivals of a trace, all of them: the tensors that trace() hands to the maps (no maps are made)."""
        del caught[:]
        use(scene)
        chains.trace(seed=seed, received=received)
        rec = caught[0] if len(caught) == 1 else {k: torch.cat([c[k] for c in caught]) for k in caught[0]}
        here = (rec["patch"] >= 0) & (rec["patch"] < NP)
        more = here & (rec["events"] > 1)
        return here & ~more, more, torch.where(here, rec["red"].double() + rec["green"].double() + rec["blue"].double(), 0.), car.patch_surface[rec["patch"].clamp(0, NP - 1).long()].long()

    _, more, flux, _ = walked(None, 0)
    cut = float(torch.quantile(flux[more], .99))
    by = lambda index, weight: torch.zeros(S, dtype=torch.float64, device=dev).index_add_(0, index, weight)
    HEAD = ("arrivals through one event", "arrivals through more events", "flux through one event", "flux through more events", "flux through more events, an arrival's cut at the 99th percentile",
            "mean logarithm of an arrival's flux through more events")
    TABLES = ("flux through more events by the surface that the chain starts on", "arrivals through more events by the surface that the chain starts on",
              "flux through one event by the surface that the chain starts on", "flux through more events by the surface that receives")
    rows, pooled = {k: [] for k in ("mitsuba", "kernels")}, {k: [] for k in ("mitsuba", "kernels")}
    for seed in range(N):
        for name, scene in (("mitsuba", None), ("kernels", ks)):
            one, more, flux, onto = walked(scene, seed)
            f1, f2 = flux * one, flux * more
            head = torch.stack([one.sum().double(), more.sum().double(), f1.sum(), f2.sum(), f2.clamp(max=cut).sum(), torch.log(flux[more]).sum() / more.sum().clamp_min(1)])
            rows[name].append(torch.cat([head, by(start, f2), by(start, more.double()), by(start, f1), by(onto, f2)]).cpu().numpy())
            if seed < 8:
                pooled[name].append(flux[more])
            del one, more, flux, onto, f1, f2
    for n, f in own.items():
        setattr(chains, n, f)
    M, K = (np.stack(rows[k]) for k in ("mitsuba", "kernels"))
    blocks = 16 if N >= 64 else 0

    def compared(m, k):
        """Means, standard errors, and the difference seed by seed with its standard error over the seeds and over ``blocks`` blocks of seeds that follow each other."""
        d, root = k - m, math.sqrt(N)
        e = float(d.std(ddof=1) / root)
        out = dict(mitsuba=float(m.mean()), mitsuba_error=float(m.std(ddof=1) / root), kernels=float(k.mean()), kernels_error=float(k.std(ddof=1) / root), difference=float(d.mean()), error=e,
                   z=float(d.mean() / max(e, 1e-300)))
        if blocks:
            b = d[:N // blocks * blocks].reshape(blocks, -1).mean(1)
            out["z_blocks"] = float(b.mean() / max(float(b.std(ddof=1) / math.sqrt(blocks)), 1e-300))
        return out

    numbers = dict(seeds=N, cut=cut)
    print(f"[events] {N} seeds, one allocation of the start points for all; a seed's two traces are compared (kernels - Mitsuba), the standard error is that of the differences;"
          f" the cut of an arrival's flux through more events: {cut:.4g}")
    for j, name in enumerate(HEAD):
        c = numbers[name] = compared(M[:, j], K[:, j])
        relative = f"{c['difference'] / c['mitsuba']:+.3%}" if j < 5 else f"{c['difference']:+.4f}"
        print(f"[events] {name}: Mitsuba {c['mitsuba']:.7g} +- {c['mitsuba_error']:.2g}, kernels {c['kernels']:.7g} +- {c['kernels_error']:.2g}; difference {relative}, {c['z']:+.1f} standard errors"
              + (f" ({c['z_blocks']:+.1f} over {blocks} blocks of seeds)" if blocks else ""))
    q = torch.tensor([.1, .5, .9, .99, .999], dtype=torch.float64, device=dev)
    quantiles = {k: torch.cat([torch.quantile(torch.cat(v), q), torch.cat(v).max()[None]]).tolist() for k, v in pooled.items()}
    numbers["quantiles"] = quantiles
    print("[events] an arrival's flux through more events, the first 8 seeds together, at 10 %, 50 %, 90 %, 99 %, 99.9 % and the largest: "
          + "; ".join(f"{k} " + " ".join(f"{x:.4g}" for x in v) for k, v in quantiles.items()))
    for t, name in enumerate(TABLES):
        m, k = (x[:, len(HEAD) + t * S:len(HEAD) + (t + 1) * S] for x in (M, K))
        table = []
        for i in np.argsort(-m.mean(0))[:10]:
            if m[:, i].mean() > 0:
                table.append(dict(compared(m[:, i], k[:, i]), surface=a.specs[i].shape_id))
        numbers[name] = table
        print(f"[events] {name}, the ten with most (Mitsuba's mean, the kernels' difference, its standard errors): "
              + "; ".join(f"{r['surface']} {r['mitsuba']:.4g} {r['difference'] / r['mitsuba']:+.2%} ({r['z']:+.1f})" for r in table))
    del pooled, start
    said["events"] = numbers
    sys.stdout.flush()


# ---------------------------------------------------------------------------------------------------- times
took = collections.defaultdict(float)


def clocked(f, label):
    def g(*args, **kw):
        wait(); t = time.perf_counter()
        try:
            return f(*args, **kw)
        finally:
            wait(); took[label] += 1e3 * (time.perf_counter() - t)
    return g


def clocked_parts(f, label):
    """For a function that hands out its work part by part."""
    def g(*args, **kw):
        it = f(*args, **kw)
        while True:
            wait(); t = time.perf_counter()
            try:
                x = next(it)
            except StopIteration:
                return
            finally:
                wait(); took[label] += 1e3 * (time.perf_counter() - t)
            yield x
    return g


@contextlib.contextmanager
def watched(wraps):
    """The named steps awaited and timed into ``took`` meanwhile. wraps: [(object or class, attribute, wrapper)]."""
    held = [(o, n, o.__dict__.get(n, None)) for o, n, _ in wraps]
    for o, n, w in wraps:
        setattr(o, n, w(getattr(o, n), f"{getattr(o, '__name__', type(o).__name__)}.{n}"))
    try:
        yield
    finally:
        for o, n, f in held:
            if f is None:
                delattr(o, n)
            else:
                setattr(o, n, f)


def medians(rows):
    return {k: float(np.median([r.get(k, 0.) for r in rows])) for k in sorted({k for r in rows for k in r})}


def steps(work, wraps, times=9, warm=2):
    """Median milliseconds of the named steps of ``work``, each awaited."""
    rows = []
    with watched(wraps):
        for k in range(warm + times):
            took.clear()
            wait(); t = time.perf_counter(); work(); wait()
            rows.append(dict(took, whole=1e3 * (time.perf_counter() - t)))
    return medians(rows[warm:])


TRACE = [(chains, n, clocked) for n in ("_allocate", "_rows", "_pass", "_walk", "_settle", "_placed", "_reconstruct", "_keep")] + [(car, "address", clocked), (ks, "follow", clocked), (MA.MeshAddress, "given_to", clocked)]
ADD = [(points, "_arriving", clocked_parts), (points, "_lay", clocked), (points, "_kinds", clocked), (SS.SplitField, "landing", clocked), (SS.SplitField, "take", clocked), (SS.SplitResponse, "incident", clocked)]
show = lambda d: ", ".join(f"{k} {v:.2f}" for k, v in d.items() if v >= .005)


if "times" in parts:
    T = {}
    trace = lambda: chains.trace(seed=R.seed, received=received)
    add = lambda: points.add(a, states.incident(moments=True), R.seed, chains.patches)
    field = states.incident()
    land = lambda: chains.incident(field, events=1)
    for name, scene in (("Mitsuba", None), ("kernels", ks)):
        use(scene)
        T[name] = dict(trace=timed(trace), trace_steps=steps(trace, TRACE), add=timed(add), add_steps=steps(add, ADD), incident=timed(land))
        print(f"[times] {name}: trace() {T[name]['trace']:.2f} ms; its steps, each awaited: {show(T[name]['trace_steps'])}")
        print(f"[times] {name}: add() {T[name]['add']:.2f} ms (with the new incident state); its steps, each awaited: {show(T[name]['add_steps'])}; incident() of the chains {T[name]['incident']:.2f} ms")
    del field
    T["memory_gb"] = torch.cuda.max_memory_reserved() / 1e9
    print(f"[times] device memory of torch at most {T['memory_gb']:.2f} GB")
    said["times"] = T
    sys.stdout.flush()


if "walk" in parts:
    import coflo.transport.delta_chains as DC
    use(ks)
    start, weight = chains._allocate(R.seed * 1000003 + 17, received)
    walk = lambda: chains._walk(start, weight, chains.count, R.seed)
    W = dict(all=timed(walk))
    events, chains.events = chains.events, 0                            # a walk of no event ends at the start point, with its light
    W["the start points with their light alone"] = timed(walk)
    chains.events = events
    charts, settle, DC.mesh_address, chains._settle = DC.mesh_address, chains._settle, (lambda carrier: None), (lambda rec: None)
    W["without the address of the arrivals"] = timed(walk)
    bare = walk()                                                       # the arrivals wait for their address: patch -1
    DC.mesh_address, chains._settle = charts, settle
    fast, run, steps_ = MA.mesh_address(car), chains.program, collections.defaultdict(list)
    for k in range(12):
        rec = {name: v.clone() for name, v in bare.items()}
        left = torch.zeros(1, dtype=torch.int32, device=car.device)
        wait(); t = [time.perf_counter()]
        rows = torch.nonzero(rec["patch"] == -1)[:, 0]; wait(); t.append(time.perf_counter())
        rows = rows[torch.argsort((rec["bin"][rows].long() << 32) | rec["pp"][rows].view(torch.int32).long())]; wait(); t.append(time.perf_counter())
        run.settle(len(rows), fast.given_to(run), rows, run.struct("Ends", NP=car.NP, left=left, **rec)); wait(); t.append(time.perf_counter())
        many = int(left); t.append(time.perf_counter())
        if k >= 3:
            for name, a, b in (("the arrivals found", 0, 1), ("brought together by triangle", 1, 2), ("the launch that addresses them", 2, 3), ("the count of those it left read back", 3, 4)):
                steps_[name].append(1e3 * (t[b] - t[a]))
    W["address"] = {name: float(np.median(v)) for name, v in steps_.items()}
    W["left to the carrier"] = many
    del bare
    rec = walk()
    W["arrivals"] = int((rec["patch"] < car.NP).sum())
    del rec
    print(f"[walk] the kernels' walk of {chains.count:,} start points with {W['arrivals']:,} arrivals, ms: " + "; ".join(f"{k} {v:.2f}" for k, v in W.items() if isinstance(v, float))
          + "; the address step by step, each awaited: " + ", ".join(f"{k} {v:.2f}" for k, v in W["address"].items()) + f"; left to the carrier's charts {many}")
    said["walk"] = W
    sys.stdout.flush()


# ---------------------------------------------------------------------------------------------------- after every edit
if "moving" in parts:
    M, frames = {}, int(P["frames"])
    for awaited in (False, True):
        for name, scene in (("Mitsuba", None), ("kernels", ks)):
            use(scene)
            rows = []
            with watched(TRACE + ADD if awaited else []):
                for k in range(-4, frames):
                    room.place(path_of(k % 40, 40)); wait()
                    took.clear()
                    t = time.perf_counter(); field = states.incident(moments=True); points.add(a, field, R.seed, chains.patches); wait(); t1 = time.perf_counter()
                    light = field.received
                    del field
                    wait(); t2 = time.perf_counter(); chains.trace(seed=R.seed, received=light); wait(); t3 = time.perf_counter()
                    if k >= 0:
                        rows.append(dict(took, **{"add()": 1e3 * (t1 - t), "trace()": 1e3 * (t3 - t2)}))
            M[name + (", steps awaited" if awaited else "")] = medians(rows)
            print(f"[moving] {name}, after every edit" + (", every step awaited: " if awaited else ": ") + show(M[name + (", steps awaited" if awaited else "")]))
    said["moving"] = M
    sys.stdout.flush()


# ---------------------------------------------------------------------------------------------------- frames
if "frame" in parts:
    F, frames = {}, int(P["frames"])
    arms = [("Mitsuba", None, None), ("kernels", ks, ks), ("Mitsuba again", None, None), ("kernels again", ks, ks)]
    if P["apart"]:
        arms += [("kernels for the chains alone", ks, None), ("kernels for the source alone", None, ks), ("Mitsuba a third time", None, None), ("kernels a third time", ks, ks)]
    for name, of_chains, of_points in arms:
        chains.scene, points.scene = of_chains, of_points
        rows = []
        for k in range(-6, frames):
            wait(); t = [time.perf_counter()]
            room.place(path_of(max(k, 0) if k >= 0 else 40 + k, 40)); wait(); t.append(time.perf_counter())
            stages = R.update(); wait(); t.append(time.perf_counter())
            R.image(1, 1000 + max(k, 0)); wait(); t.append(time.perf_counter())
            if k >= 0:
                rows.append(dict(edit=1e3 * (t[1] - t[0]), build=1e3 * (t[2] - t[1]), image=1e3 * (t[3] - t[2]), total=1e3 * (t[3] - t[0]), **{f"stage {n}": 1e3 * s for n, s in stages.items()}))
        F[name] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        print(f"[frame] {name}: " + ", ".join(f"{k} {v:.1f}" for k, v in F[name].items()))
    F["memory_gb"] = torch.cuda.max_memory_reserved() / 1e9
    print(f"[frame] device memory of torch at most {F['memory_gb']:.2f} GB")
    said["frame"] = F

save()
dining.end()
