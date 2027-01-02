"""scenes178.py: the scenes of worklog 178 as the worklogs 163, 165, 166 and results/bmw_memory load them, with the package coflo of the checkout that this file lies in (a worktree has no results/: data is named by its
full path in the main checkout).

    load(name)          name: lr3 | pillars | original | floor | dining | bmw27. Returns a Loaded:
      .renderer(pairs)  the first-hit renderer as it is by default, with the scene's generator and no Reconstructor; pairs: "dense" (nothing is passed) or "sparse" (clusters=dict(pairs="sparse"))
      .place(k)         the k-th arrangement of a motion that repeats after ``period`` frames (one object moves; every frame is an edit)
      .rest()           everything where the scene file has it (Mitsuba's scene too: the renderer is made there)
      .reference(k)     the path-traced image of arrangement k where one is on this PC, else None
"""
import gc, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = "C:/Projects/ReST-GI"
OUT = Path(MAIN) / "results/coflo178"
FRACTION = .85                                                          # of the card's 16 GB: 13.6 GB (the card drives the display)
PRICE_BMW = 6e-5                                                        # results/bmw_memory/README.md; COFLO178_PRICE: another one, for BMW27


class Loaded:
    period, price = 12, None


def load(name):
    env = dict(COFLO140C_DEVICE=str(FRACTION), COFLO150_DEVICE=str(FRACTION), COFLO158_DEVICE=str(FRACTION))
    if name == "lr3":
        env.update(COFLO140_LR3="C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml", COFLO140C_KEPT=f"{MAIN}/results/coflo140d/shelf")
        folders = ["coflo140c", "coflo140"]
    elif name == "bmw27":
        env.update(COFLO140_BMW27=f"{MAIN}/results/coflo140a/from69/scenes_bmw27/scene_bmw27_noglass.xml", COFLO140C_KEPT=f"{MAIN}/results/coflo140d/kept")
        folders = ["coflo140c", "coflo140"]
    elif name in ("pillars", "original", "floor"):
        env.update(THREE_SCENE=name, COFLO158_PATHS="2", COFLO158_BUDGET="256", COFLO158_GENERATOR=Path(f"{MAIN}/results/coflo162/three/{name}.generator").read_text().strip())
        folders = ["coflo162"]
    elif name == "dining":
        env.update(COFLO150_RESPONSES=f"{MAIN}/results/coflo150/responses", COFLO153_MODEL=f"{MAIN}/results/coflo141b/dining_nofit_1/generator.pt")
        folders = ["coflo152", "coflo150b", "coflo150a", "coflo150"]
    else:
        raise SystemExit(f"no scene {name}")
    os.environ.update(env)
    sys.path[:0] = [str(ROOT)]
    import coflo                                                        # first, and of this checkout
    assert Path(coflo.__file__).resolve().is_relative_to(ROOT), coflo.__file__
    sys.path[1:1] = [str(ROOT / "experiments" / f) for f in folders]
    import torch
    out = Loaded()
    out.name = name
    if name in ("lr3", "bmw27"):
        import scene as LR
        import generators as G
        import drjit as dr
        dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                # (wrong float32 sums on this card: experiments/external_baselines/benchmark/ours_run.py)
        s = LR.Scene(name).compile()
        s.place({})
        G.bodies(s.objects)
        file = f"{MAIN}/results/coflo140d/shelf/generator.pt" if name == "lr3" else f"{MAIN}/results/coflo140d/bmw27/repaired_1.pt"
        model = G.load(file)[0].requires_grad_(False)
        out.price = None if name == "lr3" else float(os.environ.get("COFLO178_PRICE", PRICE_BMW))          # (None: the renderer's default)
        more = {} if name == "lr3" else dict(price=out.price)
        out.renderer = lambda pairs="dense", **k: LR.FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), reconstructor=None, **more, **_pairs(pairs), **k)
        if name == "lr3":                                               # the sofa goes back by a centimetre a frame and returns (experiments/coflo166/source_time.py)
            out.place = lambda k, mitsuba=False: s.place({"sofa": ([0, 0, -.01 * (1 + k % 12)], 0.)}, mitsuba=mitsuba)
        else:                                                           # the car goes on by two centimetres a frame and returns (results/bmw_memory/fit.py)
            out.place = lambda k, mitsuba=False: s.place({"car": ([.02 * (1 + k % 12), 0, 0], 0.)}, mitsuba=mitsuba)
        out.rest, out.scene, out.carrier, out.adapter, out.generator = (lambda: s.place({})), s, s.carrier, s.adapter, file
        out.reference = lambda k: None
    elif name == "dining":
        import dining
        from coflo.training.global_training import load as load_generator
        model, meta = load_generator(os.environ["COFLO153_MODEL"])
        P = meta["settings"]
        room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
        put = lambda x, mitsuba=False: room.adapter.place(room.carrier, dining.placement(x), mitsuba=mitsuba)
        put([.5] * 5, mitsuba=True)
        out.period = 48
        out.renderer = lambda pairs="dense", **k: room.renderer(model, links=P["links"], rays=P["rays"], reconstructor=None, **_pairs(pairs), **k)
        path = lambda k: [.5 + .5 * math.sin(2 * math.pi * (n * (k % 48) / 48 + p)) for n, p in ((1, 0.), (1, .25), (2, .1), (1, .4), (1, .9))]          # every group goes to and fro (experiments/coflo150/profile_moving.py)
        out.place = lambda k, mitsuba=False: put(path(k), mitsuba=mitsuba)
        out.rest, out.scene, out.carrier, out.adapter, out.generator = (lambda: put([.5] * 5, mitsuba=True)), room, room.carrier, room.adapter, os.environ["COFLO153_MODEL"]
        out.reference = lambda k: None
    else:
        import three as T
        S = T.S
        s = T.Three(name).compile()
        d = s.canopy()
        model = s.learned()
        s.place(S.path_of(0), mitsuba=True)
        out.period = 48
        out.renderer = lambda pairs="dense", **k: s.renderer(model, medium=d, chains=dict(count=1 << 20), reconstructor=None, **_pairs(pairs), **k)
        out.place = lambda k, mitsuba=False: s.place(S.path_of(k % 48), mitsuba=mitsuba)
        out.rest, out.scene, out.carrier, out.adapter, out.generator = (lambda: s.place(S.path_of(0), mitsuba=True)), s, s.carrier, s.adapter, os.environ["COFLO158_GENERATOR"]
        refs = {}

        def reference(k):
            if not refs:
                refs.update(T.references(name))
            return refs.get(k)
        out.reference = reference
    torch.cuda.set_per_process_memory_fraction(FRACTION)
    out.model = model
    print(f"coflo of {coflo.__file__} | {name}: {int(out.carrier.NP)} patches | generator {type(model).__name__} of {out.generator} | torch at most {FRACTION * torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f} GiB", flush=True)
    return out


def _pairs(pairs):
    return {} if pairs == "dense" else dict(clusters=dict(pairs=pairs))


def free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def gb(x):
    return round(x / 1e9, 3)
