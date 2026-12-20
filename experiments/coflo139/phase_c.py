"""WL139 Stage 2 Phase C: training of the learned components (protocol_phase_c.json).

  compilers                family compilers (diffuse, rough_conductor), held and oracle evaluation
  medium                   I3 medium scatter kernel and its walk-statistics check
  operators <case>         fixed group operators of a case (near, sss: WL101 ER closures; area: Phase C compilers)
  generator <case>         Global generator with online targets: scale-only arm, validation selection
  probe <case> <steps>     timing / memory probe of the generator step (one visit plus steps; nothing saved)

Every step writes into the protocol's out directory and skips work whose output exists (resumable chain)."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
import mitsuba as mi                                    # noqa: E402

mi.set_variant("cuda_ad_rgb")
import scenes_b                                         # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier      # noqa: E402

P = json.loads((HERE / "protocol_phase_c.json").read_text(encoding="utf8"))
OUT = ROOT / P["out"]


def log_to(path):
    f = open(path, "a", encoding="utf8")

    def log(entry):
        line = json.dumps(entry) if not isinstance(entry, str) else entry
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def environment():
    return dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                mitsuba=mi.__version__, python=sys.version.split()[0])


def area_baseline(resolution=64):
    fixtures_ = scenes_b.fixtures
    fixtures_.add("ecro_use138")
    from opaque_views import C
    return scenes_b.AreaConfig(C.FIX_LIGHT["pos"], C.FIX_SPHERE_C, resolution, tag="baseline")


# ---------------------------------------------------------------------------------------------------------- compilers
def scene_descriptors():
    out = {}
    for fx in (area_baseline(), scenes_b.DielectricRoom(64)):
        for fam, d in scenes_b.material_descriptors(fx).values():
            key = tuple(round(float(v), 6) for v in d)
            out.setdefault(fam, [])
            if key not in out[fam]:
                out[fam].append(key)
    return {k: [list(v) for v in vs] for k, vs in out.items()}


def run_compilers():
    from coflo.materials import compiler as CM
    from coflo.materials.families import FAMILIES
    cfg = P["compilers"]
    OUT.mkdir(parents=True, exist_ok=True)
    scene = scene_descriptors()
    for name in cfg["families"]:
        path = OUT / f"{name}_compiler.pt"
        summary = OUT / f"{name}_compiler.json"
        if path.exists() and summary.exists():
            print(f"skip {name}: exists", flush=True)
            continue
        log = log_to(OUT / f"{name}_compiler.log")
        fam = FAMILIES[name]
        pop = cfg["population"]
        rng = np.random.default_rng([pop["rng_seed"], cfg["families"].index(name)])
        s = np.asarray(scene[name], np.float64)
        xs = fam.normalise(s)

        def draw(n):
            out = np.zeros((0, s.shape[1]))
            while len(out) < n:
                d = fam.sample(4 * n, rng)
                far = (np.abs(fam.normalise(d)[:, None] - xs[None]).max(-1) > pop["exclusion_half_width"]).all(1)
                out = np.concatenate([out, d[far]])
            return out[:n]

        tr, va = draw(pop["train"]), draw(pop["val"])
        he = np.concatenate([s, draw(pop["held_random"])])
        ref = cfg["reference"]
        t0 = time.time()
        T = CM.reference_set(fam, tr, ref["n_wi"], ref["n_wo"], ref["seeds"]["train"])
        V = CM.reference_set(fam, va, ref["n_wi"], ref["n_wo"], ref["seeds"]["val"])
        H = CM.reference_set(fam, he, ref["n_wi"], ref["n_wo"], ref["seeds"]["held"])
        t_ref = time.time() - t0
        log(dict(event="reference", family=name, seconds=t_ref, scene=scene[name]))
        tc = cfg["training"]
        comp = CM.Compiler(fam).cuda()
        t0 = time.time()
        hist, sel = CM.train(comp, fam, tr, T, steps=tc["steps"], seed=tc["seeds"][name], val=(va, V), batch=tc["batch"],
                             groups=tc["groups"], lr=tc["lr"], lr_end=tc["lr_end"], warmup=tc["warmup"], clip=tc["clip"],
                             val_every=tc["val_every"], log=log)
        t_train = time.time() - t0
        comp.eval()
        held = CM.evaluate(comp, fam, he, H)
        ns = len(s)
        oracle = {}
        for budget in cfg["oracle"]["budgets"]:
            t0 = time.time()
            po = CM.oracle_fit(fam, H, steps=budget, seed=cfg["oracle"]["seed"])

            class Fixed:
                arm = fam.arm

                def closures(self, f, d, po=po):
                    return po
            r = CM.evaluate(Fixed(), fam, he, H)
            oracle[budget] = dict(seconds=time.time() - t0, metric=r["metric"].tolist(), e2=r["e2"].tolist())
            log(dict(event="oracle", budget=budget, mean_held=float(np.mean(r["metric"]))))
        n_params = sum(p.numel() for p in comp.parameters())
        CM.save(comp, path, dict(protocol="protocol_phase_c.json", family=name, steps=tc["steps"], selected=sel,
                                 n_train=len(tr), seed=tc["seeds"][name]))
        json.dump(dict(family=name, scene_descriptors=scene[name], held_descriptors=he.tolist(), n_scene=ns,
                       held_metric=held["metric"].tolist(), held_e2=held["e2"].tolist(), oracle=oracle,
                       selected=sel, history=hist, parameters=n_params,
                       seconds=dict(reference=t_ref, training=t_train), environment=environment()),
                  open(summary, "w"), indent=1)
        log(dict(event="done", family=name, held_scene=held["metric"][:ns].tolist(),
                 held_random_mean=float(np.mean(held["metric"][ns:])), oracle_reported_mean=float(np.mean(
                     oracle[cfg["oracle"]["reported"]]["metric"])), parameters=n_params))
        del T, V, H
        torch.cuda.empty_cache()


def load_compilers():
    from coflo.materials import compiler as CM
    out = {}
    for name in P["compilers"]["families"]:
        c, fam, _ = CM.load(OUT / f"{name}_compiler.pt")
        out[name] = (c, fam)
    return out


# ------------------------------------------------------------------------------------------------------------- medium
def tour(case, split="train", row=0, light=0, resolution=64):
    r = scenes_b.wl100_configs(case, split)[row]
    return scenes_b.TourConfig(case, r["geom"], r["lights"][light], resolution=resolution, tag=f"{split}{row}_{light}")


def medium_parts(fx, car):
    from coflo.physical.tracing import medium_spec_index
    spec = medium_spec_index(fx)
    return spec, np.linalg.inv(np.asarray(fx.specs[spec].to_world, np.float64))


def run_medium():
    from coflo.training import medium_training as MT
    from coflo.transport.medium import MediumOperator
    cfg = P["medium"]
    path, summary = OUT / "sss_kernel.pt", OUT / "sss_kernel.json"
    if path.exists() and summary.exists():
        print("skip medium: exists", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    log = log_to(OUT / "sss_kernel.log")
    fx = tour(cfg["case"])
    car = SurfaceCarrier(fx.specs, device="cuda")
    spec, to_object = medium_parts(fx, car)
    t0 = time.time()
    kernel, hist = MT.train_kernel(fx, car, spec, to_object, steps=cfg["steps"], seed=cfg["seed"],
                                   per_address=cfg["per_address"], refresh=cfg["refresh"], log=log)
    seconds = time.time() - t0
    MT.save(kernel, path, dict(protocol="protocol_phase_c.json", steps=cfg["steps"], seed=cfg["seed"]))
    op = MediumOperator(car, spec, kernel, to_object, fx.medium["sigma"])
    ck = cfg["check"]
    S0a, _, _ = MT.walk_statistics(fx, car, spec, op.patches, ck["per_address"], ck["walk_statistics_seeds"][0])
    S0b, _, _ = MT.walk_statistics(fx, car, spec, op.patches, ck["per_address"], ck["walk_statistics_seeds"][1])
    S0 = (S0a + S0b) / 2
    rel = lambda a, b: float(torch.linalg.norm(a - b) / torch.linalg.norm(b))
    check = dict(pair_rel=rel(op.K0, S0), noise_floor=rel((S0a - S0b) / 2, S0),
                 albedo_kernel=op.K0.sum(1).mean(0).tolist(), albedo_walks=S0.sum(1).mean(0).tolist())
    json.dump(dict(check=check, seconds=seconds, parameters=sum(p.numel() for p in kernel.parameters()),
                   history=hist if isinstance(hist, list) else None, environment=environment()),
              open(summary, "w"), indent=1)
    log(dict(event="done", **check, seconds=seconds))


def load_medium_factory(kernel):
    from coflo.transport.medium import MediumOperator, ballistic_matrix

    def build(fx, car):
        spec, to_object = medium_parts(fx, car)
        op = MediumOperator(car, spec, kernel, to_object, fx.medium["sigma"])
        return op, ballistic_matrix(fx, op, 1024, 5)
    return build


# ---------------------------------------------------------------------------------------------------------- operators
def configure_case(case, split):
    if case == "area":
        rows = scenes_b.area_configs(split)

        def configure(index):
            r = rows[index]
            fx = scenes_b.AreaConfig(r["light"], r["sphere"], 64, tag=f"{split}{index}")
            car = SurfaceCarrier(fx.specs, device="cuda")
            return fx, car, scenes_b.group_scale_fn(fx, car)
        return configure, len(rows)
    rows = scenes_b.wl100_configs(case, split)

    def configure(index):
        row, light = rows[index // 4], index % 4
        fx = scenes_b.TourConfig(case, row["geom"], row["lights"][light], resolution=64, tag=f"{split}{index}")
        car = SurfaceCarrier(fx.specs, device="cuda")
        return fx, car, scenes_b.group_scale_fn(fx, car)
    return configure, 4 * len(rows)


def run_operators(case):
    path = OUT / f"{case}_operators.pt"
    if path.exists():
        print(f"skip operators {case}: exists", flush=True)
        return
    cfg = P["operators"][case]
    t0 = time.time()
    if case == "area":
        fx = area_baseline()
        car = SurfaceCarrier(fx.specs, device="cuda")
        gs = scenes_b.group_scale_fn(fx, car)
        ops, states = scenes_b.learned_operators(fx, car, gs, load_compilers(), cfg["per_node"], seed=cfg["seed"])
        meta = dict(states=states)
    else:
        from coflo.physical.response_sampling import point_response
        from coflo.transport.operator import AngularCompiler
        fx = tour(case)
        car = SurfaceCarrier(fx.specs, device="cuda")
        gs = scenes_b.group_scale_fn(fx, car)
        reps = scenes_b.representatives(car, gs, per_group=cfg["per_group"], seed=cfg["representatives_seed"])
        comp = AngularCompiler(car.nz, car.nphi, 7, 11)
        ops = {}
        for g, rr in reps.items():
            Ks = [comp.compile([point_response(fx, car, p, q, sc, seed=17 + i)], cfg["per_node"], seed=100 + 7 * g + i)
                  for i, (p, q, sc) in enumerate(rr)]
            ops[g] = sum(Ks) / len(Ks)
        meta = {}
    torch.save(dict(operators={g: K.cpu() for g, K in ops.items()}, meta=dict(meta, case=case, seconds=time.time() - t0,
                                                                                protocol="protocol_phase_c.json")), path)
    print(f"operators {case}: groups {sorted(ops)} {time.time() - t0:.0f}s", flush=True)


def load_operators(case):
    d = torch.load(OUT / f"{case}_operators.pt", map_location="cpu", weights_only=False)
    return {g: K.cuda() for g, K in d["operators"].items()}


# --------------------------------------------------------------------------------------------------------- generators
def frame_of(car):
    n = car.NP
    pts, _, _ = car.rays(torch.arange(n, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"),
                         torch.full((n, 4), .5, dtype=torch.float64, device="cuda"))
    lo, hi = pts.min(0).values, pts.max(0).values
    return (((lo + hi) / 2).tolist(), float((hi - lo).max() / 2))


def generator_setup(case):
    from coflo.training import global_training as GT
    g = P["generators"]
    c = g["cases"][case]
    ops = load_operators(case)
    medium = None
    if case == "sss":
        from coflo.training import medium_training as MT
        kernel, _ = MT.load(OUT / "sss_kernel.pt")
        medium = load_medium_factory(kernel)
    configure, count = configure_case(case, "train")
    _, car0, _ = configure(0)
    frame = frame_of(car0)
    del car0
    tg = g["targets"]
    src = GT.OnlineRecords(configure, count, ops, c["depth"], frame, launches=tg["launches"], packets=tg["packets"],
                           seed=tg["record_seed"], relation_rays=tg["relation_rays"], medium=medium)
    return ops, src, frame, medium


def run_generator(case, probe_steps=None, child=False):
    from coflo.training import global_training as GT
    from coflo.transport.generator import GlobalGenerator
    g = P["generators"]
    c = g["cases"][case]
    final = OUT / f"{case}_generator_final.pt"
    if probe_steps is None and final.exists():
        print(f"skip generator {case}: exists", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    log = log_to(OUT / (f"{case}_probe.log" if probe_steps else f"{case}_generator.log"))
    torch.cuda.reset_peak_memory_stats()
    t_setup = time.time()
    ops, src, frame, medium = generator_setup(case)
    model = GlobalGenerator()
    last = OUT / f"{case}_generator_last.ckpt"
    resuming = probe_steps is None and last.exists()     # an interrupted run continues from its last checkpoint
    if not resuming:
        t0 = time.time()
        first = src.load(0, -1)
        GT.initialise_scale(model.cuda(), first, ops, getattr(first, "medium", None))
        log(dict(event="scale_initialised", seconds=time.time() - t0, record=first.info, setup_seconds=t0 - t_setup))
        del first
        GT.release_device_memory()
    meta = dict(protocol="protocol_phase_c.json", case=case, depth=c["depth"], frame=frame, seed=c["seed"])
    if probe_steps:
        t0 = time.time()
        GT.train(model, src, ops, steps=probe_steps, seed=c["seed"], chunk=g["chunk"], steps_per_record=g["steps_per_record"],
                 lr=g["lr"], lr_final=g["lr_final"], warmup=min(g["warmup"], probe_steps), clip=g["clip"],
                 log=lambda h: log(dict(h, mem_gb=round(torch.cuda.memory_allocated() / 1e9, 2))))
        log(dict(event="probe", steps=probe_steps, seconds=time.time() - t0,
                 peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
        return
    if not resuming:
        GT.save(model, OUT / f"{case}_generator_scale_only.pt", dict(meta, step=0, arm="scale_only"))
    v = g["validation"]
    vconf, _ = configure_case(case, "val")
    vsrc = GT.OnlineRecords(vconf, 2, ops, c["depth"], frame, launches=v["launches"], packets=g["targets"]["packets"],
                            seed=v["record_seed"], relation_rays=g["targets"]["relation_rays"], medium=medium)
    vidx = [0, 4] if case != "area" else [0, 1]          # WL100 val rows 0 and 1 (lighting 0); area val rows 0 and 1
    best = dict(loss=float("inf"), step=0)
    history_val = []
    selected = {}                                        # CPU copy of the selected weights (stored with each checkpoint)

    def on_checkpoint(m, step):
        # the validation records are rebuilt with their fixed seeds at each checkpoint (one resident at a time)
        t_v, res = time.time(), []
        GT.release_device_memory()                        # return the allocator's reserve before a validation build
        for i in vidx:
            r = vsrc.load(i, 0)
            res.append(GT.evaluate(m, r, ops))
            del r
            GT.release_device_memory()
        mean = float(np.mean([x["loss"] for x in res]))
        entry = dict(event="validation", step=step, mean_loss=mean, records=res, seconds=time.time() - t_v,
                     free_gb=round(torch.cuda.mem_get_info()[0] / 1e9, 2),
                     peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        history_val.append(entry)
        log(entry)
        if mean < best["loss"]:
            best.update(loss=mean, step=step)
            selected["state"] = {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}
            GT.save(m, OUT / f"{case}_generator.pt", dict(meta, step=step, arm="trained", selected_on="validation",
                                                         validation_loss=mean))

    def checkpoint_state():
        return dict(best=dict(best), history_val=list(history_val), selected=selected.get("state"))

    def restore(st):
        # the validation record and the selected weights as of the checkpoint; the selected file is rewritten from
        # the checkpoint so that it never holds weights of an interrupted stretch after it
        best.update(st["best"])
        history_val[:] = st["history_val"]
        if st["selected"] is not None:
            selected["state"] = st["selected"]
            sel = GlobalGenerator(**model.config)
            sel.load_state_dict(st["selected"])
            GT.save(sel, OUT / f"{case}_generator.pt", dict(meta, step=best["step"], arm="trained",
                                                           selected_on="validation", validation_loss=best["loss"]))

    builds = [0]                                         # records built by this process (training and validation)
    for source in (src, vsrc):
        source.load = (lambda f: lambda *a, **k: (builds.__setitem__(0, builds[0] + 1), f(*a, **k))[1])(source.load)

    t0 = time.time()
    hist = GT.train(model, src, ops, steps=g["steps"], seed=c["seed"], chunk=g["chunk"],
                    steps_per_record=g["steps_per_record"], lr=g["lr"], lr_final=g["lr_final"], warmup=g["warmup"],
                    clip=g["clip"], log=log, checkpoint=last, checkpoint_every=v["every"], meta=meta,
                    on_checkpoint=on_checkpoint, checkpoint_state=checkpoint_state, resume=resuming,
                    on_resume=lambda st: restore(st),
                    stop_after_checkpoint=(lambda step: builds[0] >= BUILD_LIMIT) if child else None)
    if hist[-1]["step"] + 1 < g["steps"]:
        log(dict(event="process_limit", step=hist[-1]["step"] + 1, builds=builds[0]))
        sys.exit(EXIT_CONTINUE)
    seconds = time.time() - t0
    GT.save(model, final, dict(meta, step=g["steps"], arm="trained_final"))
    json.dump(dict(case=case, history=hist, validation=history_val, selected=best, seconds=seconds,
                   parameters=sum(p.numel() for p in model.parameters()),
                   peak_gb=torch.cuda.max_memory_allocated() / 1e9, environment=environment()),
              open(OUT / f"{case}_history.json", "w"))
    log(dict(event="done", case=case, seconds=seconds, selected=best))


BUILD_LIMIT = 180       # records per training process: Dr.Jit's OptiX compile fails after about 300 (WL139 worklog)
EXIT_CONTINUE = 75      # a training process ended at a checkpoint to be continued by a fresh one
CHILD_RUNS = 16         # training processes per generator step


def supervise_generator(case):
    """Runs generator training as a sequence of fresh processes, each resuming from the last checkpoint; a process
    ends after a checkpoint once it has built BUILD_LIMIT records, or when it fails."""
    final = OUT / f"{case}_generator_final.pt"
    failures = 0
    for run in range(CHILD_RUNS):
        if final.exists():
            break
        rc = subprocess.call([sys.executable, "-u", "-B", str(Path(__file__).resolve()), "generator", case],
                             env=dict(os.environ, COFLO139_CHILD="1"))
        print(f"supervisor {case}: process {run} exit {rc}", flush=True)
        failures = 0 if rc in (0, EXIT_CONTINUE) else failures + 1
        if failures >= 3:                                # three failures in a row: not the transient OptiX failure
            break
    if not final.exists():
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["compilers", "medium", "operators", "generator", "probe"])
    ap.add_argument("case", nargs="?")
    ap.add_argument("steps", nargs="?", type=int)
    a = ap.parse_args()
    if a.step == "compilers":
        run_compilers()
    elif a.step == "medium":
        run_medium()
    elif a.step == "operators":
        run_operators(a.case)
    elif a.step == "generator":
        if os.environ.get("COFLO139_CHILD"):
            run_generator(a.case, child=True)
        else:
            supervise_generator(a.case)
    else:
        run_generator(a.case, probe_steps=a.steps or 64)


if __name__ == "__main__":
    main()
