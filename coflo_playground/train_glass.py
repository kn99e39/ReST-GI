"""Learned components of the playground's glass scene: WL130A A_SPH (scene130a.catalogue; the WL128/WL130 plain D01
room, smooth clear glass sphere r = 0.3 at (0, 0.45, 0), ior 1.5, white spherical emitter r = 0.15, L = 60, at
(0.45, 1.65, -0.60), cameras V0 / V1), built with experiments/coflo139/scenes_b.DielectricRoom (same room, sphere and
emitter model as WL130B S128; only the light position is overridden).

  operators   group operators of the room from the WL139 Phase C family compilers at the D01 room descriptors (as
              the Phase D "dielectric_room" operators: per_node 4096, seed 100)
  generator   Global generator, trained as WL139 Phase C trains the area generator (same schedule, depth 16, online
              records, validation selection every 2,000 steps) on glass-room configurations that move the sphere and
              the light. The glass boundary is a domain boundary (group -1, no surface operator): S E is zero there,
              so its target rows are removed from every record (target 0, normaliser 1). The generator is therefore
              trained for the incident state on the opaque surfaces only; the playground composes it with the
              generated E set to zero on the glass boundary (the dielectric operator then receives the coupled
              rays of the explicit arms and of the learned arm's continuation, not E itself).
  supervise   runs the generator as a sequence of processes that resume from the last checkpoint (OptiX compile
              fails after about 300 scene builds per process; experiments/coflo139/phase_c.supervise_generator)
  produce     record producers. A record depends only on its (configuration, visit) seed and the visit order only
              on the training seed, so the order train() will request is reproduced here (schedule()) and PRODUCERS
              processes build the records ahead of the trainer into queue/ (rec_<visit>.pt); the trainer reads them in
              the same order and builds a record itself only if one does not arrive. Records, order and schedule are
              those of an online run; only the building runs in parallel (record building is host-bound in Dr.Jit,
              about 51 % GPU utilisation with one builder). The two validation records are identical at every
              checkpoint (same seed), so they are built once (queue/val_<i>.pt) and reused.

The coflo package comes from the frozen export of 70c51f37 (COFLO_FROZEN), not from the working tree. Outputs go to
results/coflo_playground/glass/ (glass_operators.pt, glass_generator.pt selected, glass_generator_final.pt,
glass_generator_scale_only.pt, glass_generator_last.ckpt, glass_history.json, glass_generator.log).

  python -u coflo_playground/train_glass.py operators
  python -u coflo_playground/train_glass.py probe [steps]
  python -u coflo_playground/train_glass.py supervise
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = os.environ.get("COFLO_FROZEN", str(ROOT / "results/coflo139c/frozen_coflo_70c51f37"))
sys.path.insert(0, FROZEN)
import coflo                                                            # noqa: E402,F401  (frozen package first)
sys.path[1:1] = [str(ROOT), str(ROOT / "experiments/coflo139")]
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402
import phase_c as PC                                                    # noqa: E402  (sets the Mitsuba variant)
import scenes_b                                                         # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.training import global_training as GT                        # noqa: E402
from coflo.transport.generator import GlobalGenerator                   # noqa: E402

OUT = ROOT / "results/coflo_playground/glass"
S128 = json.loads((ROOT / "experiments/coflo139/stage1.json").read_text(encoding="utf8"))["fixtures"]["S128"]
SPHERE0 = np.asarray(S128["configuration"]["object"]["c"], np.float64)      # = WL130A A_SPH (0, 0.45, 0)
LIGHT0 = np.array([0.45, 1.65, -0.60])                                       # WL130A A_SPH (D01 FIX_LIGHT)
SPHERE_MOVED = np.array([-0.45, 0.45, 0.25])                                 # WL130A E2_MOV (D01 FIX_SPHERE_C_MOVED)
DEPTH = 16                       # the D01 room depth of the area generator
OPS = dict(per_node=4096, seed=100)
SEED = 1394405
BUILD_LIMIT, EXIT_CONTINUE, CHILD_RUNS = 180, 75, 20
QUEUE = OUT / "queue"
PRODUCERS = int(os.environ.get("GLASS_PRODUCERS", "2"))     # record producer processes
AHEAD, WAIT_ONLINE, PRODUCER_STAGGER = 5, 1800, 90         # visits built ahead, seconds before building online, start gap
P_GLASS = 608                                    # patches of every glass-room carrier (checked by the producers)
G = PC.P["generators"]


def glass_configs(split="train", seed=1395):
    """Sphere centres (A_SPH height, x, z in [-1, 1]) x light positions (A_SPH height, x, z in [-1, 1]);
    train 64 x 4, val 2 x 1: A_SPH itself and the E2_MOV sphere move under the A_SPH light."""
    rng = np.random.default_rng([seed, ("train", "val").index(split)])
    if split == "val":
        spheres = [SPHERE0, SPHERE_MOVED]
        lights = [LIGHT0]
    else:
        spheres = [np.array([rng.uniform(-1, 1), SPHERE0[1], rng.uniform(-1, 1)]) for _ in range(64)]
        lights = [np.array([rng.uniform(-1, 1), LIGHT0[1], rng.uniform(-1, 1)]) for _ in range(4)]
    return [dict(sphere=s.tolist(), light=l.tolist(), index=i * len(lights) + j)
            for i, s in enumerate(spheres) for j, l in enumerate(lights)]


def configure_split(split):
    rows = glass_configs(split)

    def configure(index):
        r = rows[index]
        fx = scenes_b.DielectricRoom(64, sphere=r["sphere"], light=r["light"], tag=f"{split}{index}")
        car = SurfaceCarrier(fx.specs, device="cuda")
        return fx, car, scenes_b.group_scale_fn(fx, car)
    return configure, len(rows)


class GlassRecords(GT.OnlineRecords):
    """OnlineRecords whose target rows on the glass boundary are removed (target 0, normaliser 1)."""

    def build(self, index, visit, to_cpu):
        adapter, carrier, group_scale = self.configure(index)
        d = GT.build_record(adapter, carrier, group_scale, self.operators, self.depth, self.frame, launches=self.launches,
                            count=self.packets, seed=self.seed + 1000 * (visit + 2), relation_rays=self.relation_rays,
                            to_cpu=to_cpu)
        glass = (carrier.patch_surface == carrier.index["object"]).to(d["target"].device)
        d["target"][glass] = 0
        d["den"][glass] = 1
        d["info"] = dict(d["info"], index=index, visit=visit, glass_patches=int(glass.sum()))
        del adapter, carrier
        return d

    def load(self, index, visit, device="cuda"):
        d = self.build(index, visit, to_cpu=False)
        record = GT.Record(d, device)
        record.info = d["info"]
        return record


def schedule(count, steps, seed, chunk, steps_per_record, patches=P_GLASS):
    """(configuration, visit) of every visit of train() with these settings, in order: the visit order of
    coflo.training.global_training.train, reproduced from its generator (one randperm of the configurations per
    pass, one randperm of the patches per step)."""
    gen = torch.Generator().manual_seed(int(seed))
    out, order, pos = [], None, 0
    for visit in range(-(-steps // steps_per_record)):
        if order is None or pos >= len(order):
            order, pos = torch.randperm(count, generator=gen).tolist(), 0
        out.append((order[pos], visit))
        for _ in range(min(steps_per_record, steps - visit * steps_per_record)):
            torch.randperm(patches, generator=gen)
        pos += 1
    return out


def train_schedule():
    return schedule(len(glass_configs("train")), G["steps"], SEED, G["chunk"], G["steps_per_record"])


def _save(d, path):
    tmp = path.with_suffix(".tmp")
    torch.save(d, tmp)
    tmp.replace(path)


def _consumed():
    try:
        return int((QUEUE / "consumed.txt").read_text())
    except (OSError, ValueError):
        return -1


class QueueRecords:
    """The trainer's record source: visit k comes from queue/rec_<k>.pt, written by the producers; the files of
    earlier visits are removed when visit k starts (an interrupted visit is reloaded from its file on resume)."""

    def __init__(self, online, log):
        self.online, self.log, self.order = online, log, train_schedule()

    def __len__(self):
        return len(self.online)

    def load(self, index, visit, device="cuda"):
        if visit < 0:
            return self.online.load(index, visit, device)
        if self.order[visit] != (index, visit):
            raise RuntimeError(f"visit {visit}: train() asks for {(index, visit)}, schedule has {self.order[visit]}")
        (QUEUE / "consumed.txt").write_text(str(visit))
        for f in QUEUE.glob("rec_*.pt"):
            if int(f.stem[4:]) < visit:
                f.unlink()
        path, t0 = QUEUE / f"rec_{visit:05d}.pt", time.time()
        while not path.exists() and time.time() - t0 < WAIT_ONLINE:
            time.sleep(1)
        if not path.exists():
            self.log(dict(event="online_build", visit=visit, index=index, waited=time.time() - t0))
            return self.online.load(index, visit, device)
        record = GT.Record(path, device)
        return record


class CachedRecords:
    """Validation records: built once (queue/val_<i>.pt, by producer 0 or here) and reused at every checkpoint."""

    def __init__(self, online):
        self.online = online

    def __len__(self):
        return len(self.online)

    def load(self, index, visit, device="cuda"):
        path = QUEUE / f"val_{index}.pt"
        if not path.exists():
            _save(self.online.build(index, visit, to_cpu=True), path)
        return GT.Record(path, device)


def run_operators():
    path = OUT / "glass_operators.pt"
    if path.exists():
        print("skip operators: exists", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fx = scenes_b.DielectricRoom(64, light=LIGHT0.tolist(), tag="A_SPH")
    car = SurfaceCarrier(fx.specs, device="cuda")
    gs = scenes_b.group_scale_fn(fx, car)
    ops, states = scenes_b.learned_operators(fx, car, gs, PC.load_compilers(), OPS["per_node"], seed=OPS["seed"])
    torch.save(dict(operators={g: K.cpu() for g, K in ops.items()},
                    meta=dict(states=states, case="glass", seconds=time.time() - t0, source="Phase C family compilers "
                              "at the D01 room descriptors (as the Phase D dielectric_room operators)", scene="WL130A A_SPH", **OPS)), path)
    print(f"operators glass: groups {sorted(ops)} {time.time() - t0:.0f}s", flush=True)


def load_operators():
    d = torch.load(OUT / "glass_operators.pt", map_location="cpu", weights_only=False)
    return {g: K.cuda() for g, K in d["operators"].items()}


def setup():
    ops = load_operators()
    configure, count = configure_split("train")
    _, car0, _ = configure(0)
    frame = PC.frame_of(car0)
    assert car0.NP == P_GLASS, car0.NP
    del car0
    tg = G["targets"]
    src = GlassRecords(configure, count, ops, DEPTH, frame, launches=tg["launches"], packets=tg["packets"],
                       seed=tg["record_seed"] + 5, relation_rays=tg["relation_rays"])
    return ops, src, frame


def validation_source(ops, frame):
    v = G["validation"]
    vconf, nval = configure_split("val")
    return GlassRecords(vconf, nval, ops, DEPTH, frame, launches=v["launches"], packets=G["targets"]["packets"],
                        seed=v["record_seed"] + 5, relation_rays=G["targets"]["relation_rays"])


def produce(worker, workers):
    """Producer `worker` of `workers`: builds the training visits k with k % workers == worker, at most AHEAD
    visits ahead of the trainer (queue/consumed.txt); producer 0 first builds the validation records. Exits
    EXIT_CONTINUE after BUILD_LIMIT scene builds (a fresh process continues), 0 when its visits are done."""
    QUEUE.mkdir(parents=True, exist_ok=True)
    ops, src, frame = setup()
    builds, order = 1, train_schedule()
    if worker == 0:
        vsrc = validation_source(ops, frame)
        for i in range(len(vsrc)):
            path = QUEUE / f"val_{i}.pt"
            if not path.exists():
                t0 = time.time()
                _save(vsrc.build(i, 0, to_cpu=True), path)
                builds += 1
                print(json.dumps(dict(event="val_built", index=i, seconds=time.time() - t0)), flush=True)
                GT.release_device_memory()
    for k in range(worker, len(order), workers):
        path = QUEUE / f"rec_{k:05d}.pt"
        if k < _consumed() or path.exists():
            continue
        while k > _consumed() + AHEAD:
            if (OUT / "glass_generator_final.pt").exists():
                return
            time.sleep(2)
        if builds >= BUILD_LIMIT:
            sys.exit(EXIT_CONTINUE)
        index, visit = order[k]
        t0 = time.time()
        _save(src.build(index, visit, to_cpu=True), path)
        builds += 1
        GT.release_device_memory()
        print(json.dumps(dict(event="built", visit=k, index=index, seconds=round(time.time() - t0, 1),
                              at=time.strftime("%H:%M:%S"))), flush=True)


def produce_loop(worker, workers):
    failures = 0
    while not (OUT / "glass_generator_final.pt").exists():
        rc = subprocess.call([sys.executable, "-u", "-B", str(Path(__file__).resolve()), "produce", str(worker),
                              str(workers)])
        print(f"producer {worker}: exit {rc}", flush=True)
        if rc == 0:
            return
        failures = 0 if rc == EXIT_CONTINUE else failures + 1
        if failures >= 3:
            sys.exit(1)


def run_generator(probe_steps=None, child=False):
    final = OUT / "glass_generator_final.pt"
    if probe_steps is None and final.exists():
        print("skip generator: exists", flush=True)
        return
    log = PC.log_to(OUT / ("glass_probe.log" if probe_steps else "glass_generator.log"))
    torch.cuda.reset_peak_memory_stats()
    t_setup = time.time()
    ops, online, frame = setup()
    src = online if probe_steps else QueueRecords(online, lambda e: log(e))
    model = GlobalGenerator()
    last = OUT / "glass_generator_last.ckpt"
    resuming = probe_steps is None and last.exists()
    if not resuming:
        t0 = time.time()
        first = src.load(0, -1)
        GT.initialise_scale(model.cuda(), first, ops)
        log(dict(event="scale_initialised", seconds=time.time() - t0, record=first.info, setup_seconds=t0 - t_setup))
        del first
        GT.release_device_memory()
    meta = dict(source="coflo_playground/train_glass.py", case="glass", depth=DEPTH, frame=frame, seed=SEED,
                glass_targets="removed (domain boundary, no surface operator)", scene="WL130A A_SPH", coflo="70c51f37 frozen export")
    if probe_steps:
        t0 = time.time()
        GT.train(model, src, ops, steps=probe_steps, seed=SEED, chunk=G["chunk"], steps_per_record=G["steps_per_record"],
                 lr=G["lr"], lr_final=G["lr_final"], warmup=min(G["warmup"], probe_steps), clip=G["clip"],
                 log=lambda h: log(dict(h, mem_gb=round(torch.cuda.memory_allocated() / 1e9, 2))))
        log(dict(event="probe", steps=probe_steps, seconds=time.time() - t0,
                 peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
        return
    if not resuming:
        GT.save(model, OUT / "glass_generator_scale_only.pt", dict(meta, step=0, arm="scale_only"))
    v = G["validation"]
    vsrc = CachedRecords(validation_source(ops, frame))
    nval = len(vsrc)
    best, history_val, selected = dict(loss=float("inf"), step=0), [], {}

    def on_checkpoint(m, step):
        t_v, res = time.time(), []
        GT.release_device_memory()
        for i in range(nval):
            r = vsrc.load(i, 0)
            res.append(GT.evaluate(m, r, ops))
            del r
            GT.release_device_memory()
        mean = float(np.mean([x["loss"] for x in res]))
        entry = dict(event="validation", step=step, mean_loss=mean, records=res, seconds=time.time() - t_v,
                     free_gb=round(torch.cuda.mem_get_info()[0] / 1e9, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        history_val.append(entry)
        log(entry)
        if mean < best["loss"]:
            best.update(loss=mean, step=step)
            selected["state"] = {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}
            GT.save(m, OUT / "glass_generator.pt", dict(meta, step=step, arm="trained", selected_on="validation",
                                                        validation_loss=mean))

    def checkpoint_state():
        return dict(best=dict(best), history_val=list(history_val), selected=selected.get("state"))

    def restore(st):
        best.update(st["best"])
        history_val[:] = st["history_val"]
        if st["selected"] is not None:
            selected["state"] = st["selected"]
            sel = GlobalGenerator(**model.config)
            sel.load_state_dict(st["selected"])
            GT.save(sel, OUT / "glass_generator.pt", dict(meta, step=best["step"], arm="trained", selected_on="validation",
                                                          validation_loss=best["loss"]))

    builds = [0]                    # scene builds of this process (online records only)
    for source in (online, vsrc.online):
        source.build = (lambda f: lambda *a, **k: (builds.__setitem__(0, builds[0] + 1), f(*a, **k))[1])(source.build)
    t0 = time.time()
    hist = GT.train(model, src, ops, steps=G["steps"], seed=SEED, chunk=G["chunk"], steps_per_record=G["steps_per_record"],
                    lr=G["lr"], lr_final=G["lr_final"], warmup=G["warmup"], clip=G["clip"], log=log, checkpoint=last,
                    checkpoint_every=v["every"], meta=meta, on_checkpoint=on_checkpoint, checkpoint_state=checkpoint_state,
                    resume=resuming, on_resume=restore,
                    stop_after_checkpoint=(lambda step: builds[0] >= BUILD_LIMIT) if child else None)
    if hist[-1]["step"] + 1 < G["steps"]:
        log(dict(event="process_limit", step=hist[-1]["step"] + 1, builds=builds[0]))
        sys.exit(EXIT_CONTINUE)
    GT.save(model, final, dict(meta, step=G["steps"], arm="trained_final"))
    json.dump(dict(case="glass", history=hist, validation=history_val, selected=best, seconds=time.time() - t0,
                   parameters=sum(p.numel() for p in model.parameters()), peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                   environment=PC.environment(), configs=dict(train=glass_configs("train"), val=glass_configs("val"))),
              open(OUT / "glass_history.json", "w"))
    log(dict(event="done", case="glass", seconds=time.time() - t0, selected=best))


def supervise():
    final = OUT / "glass_generator_final.pt"
    QUEUE.mkdir(parents=True, exist_ok=True)
    producers = []

    def start_producers():
        # the trainer's first process builds the scale-initialisation record alone (three concurrent builders
        # overfill the 16 GB card); producers start after it, PRODUCER_STAGGER seconds apart
        started = OUT / "glass_generator_scale_only.pt"
        while not started.exists() and child.poll() is None:
            time.sleep(5)
        for w in range(PRODUCERS):
            if w:
                time.sleep(PRODUCER_STAGGER)
            producers.append(subprocess.Popen([sys.executable, "-u", "-B", str(Path(__file__).resolve()), "produce_loop",
                                               str(w), str(PRODUCERS)], stdout=open(OUT / f"producer_{w}.log", "a"),
                                              stderr=subprocess.STDOUT))
    failures = 0
    for run in range(CHILD_RUNS):
        if final.exists():
            break
        child = subprocess.Popen([sys.executable, "-u", "-B", str(Path(__file__).resolve()), "generator"],
                                 env=dict(os.environ, GLASS_CHILD="1"))
        if not producers:
            start_producers()
        rc = child.wait()
        print(f"supervisor glass: process {run} exit {rc}", flush=True)
        failures = 0 if rc in (0, EXIT_CONTINUE) else failures + 1
        if failures >= 3:
            break
    for p in producers:
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.terminate()
    if not final.exists():
        sys.exit(1)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    step = sys.argv[1]
    if step == "operators":
        run_operators()
    elif step == "probe":
        run_generator(probe_steps=int(sys.argv[2]) if len(sys.argv) > 2 else 64)
    elif step == "generator":
        run_generator(child=os.environ.get("GLASS_CHILD") == "1")
    elif step == "produce":
        produce(int(sys.argv[2]), int(sys.argv[3]))
    elif step == "produce_loop":
        produce_loop(int(sys.argv[2]), int(sys.argv[3]))
    elif step == "schedule_check":
        print(json.dumps(train_schedule()[:8]))
    elif step == "supervise":
        run_operators()
        supervise()
    else:
        raise SystemExit(f"unknown step {step}")
