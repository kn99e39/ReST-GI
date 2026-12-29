"""train.py out_folder [--steps N] [--set key=value ..]: trains the Global generator of the Dining Room on random placements of its moving parts and follows its error on
placements that it is never trained on.

Settings of the generator and of the loss are those that worklog 140A found for the still mesh scenes; what is new is that every record is another placement."""

import argparse
import json
import math
import time
from pathlib import Path

import dining                                                           # first
import torch
import teach
from coflo.training import global_training as GT
from coflo.transport.generator import GlobalGenerator

DEFAULTS = dict(patch_size=.8, budget=None, depth=8, seed=1500, steps=6000, steps_per_record=8, lr=1e-3, lr_final=1e-5, warmup=300, clip=10., floor=.05, bright=.95, turns=8,
                octaves=10, by_place=True, check_every=500, held_out=8, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1), rays=16, small=None)


def errors(model, record, room):
    """The generated light S E of a record against the taught one: relative L2 of the flux per patch, per direction bin and per place, and the total."""
    with torch.no_grad():
        got = [torch.cat(x) for x in zip(*(y for _, y in GT.predict_bins(model, record, room.operators, places=True)))]
    bins, places = record.bins()[0], record.places()[0]
    l2 = lambda x, y: float((x - y).double().norm() / y.double().norm())
    return dict(patch=l2(got[0].sum(1), bins.sum(1)), bin=l2(got[0], bins), place=l2(got[1], places), light=float(got[0].sum() / bins.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    P = dict(DEFAULTS, **{k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(P, indent=1), encoding="utf8")
    log = open(out / "train.log", "a", encoding="utf8")

    def say(**e):
        line = json.dumps({k: float(f"{v:.5g}") if isinstance(v, float) else v for k, v in e.items()})
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    t0 = time.time()
    room = dining.Room(256, 256, P["patch_size"], P["budget"], log=lambda s: say(event="scene", text=s)).compile()
    renderer = room.renderer(None, links=P["links"], rays=P["rays"], reconstructor=None)
    say(event="relation", patches=room.carrier.NP, entries=len(renderer.coupling.rel.row), seconds=time.time() - t0)
    records = teach.Placements(room, renderer, P["depth"], max(1, math.ceil(P["steps"] / P["steps_per_record"])), P["seed"], P["floor"])
    held = teach.Placements(room, renderer, P["depth"], P["held_out"], P["seed"] + 1, P["floor"])
    checks = [held.load(k, 0) for k in range(len(held))]
    torch.manual_seed(P["seed"] + 2)
    model = GlobalGenerator(octaves=P["octaves"], by_place=P["by_place"]).to("cuda")
    model.scale_ready.fill_(True)
    model.log_scale.data.add_(-math.log(errors(model, checks[0], room)["light"]))
    # what no learning gives: the light of one placement taken for that of another
    l2 = lambda x, y: float((x - y).double().norm() / y.double().norm())
    still = [l2(checks[0].bins()[0].sum(1), c.bins()[0].sum(1)) for c in checks[1:]]
    say(event="placements", held_out=held.v, light_of_the_first_for_the_others=still, seconds=time.time() - t0)
    best = []

    def check(model, step):
        model.eval()
        e = [errors(model, c, room) for c in checks]
        mean = {k: sum(x[k] for x in e) / len(e) for k in e[0]}
        best.append(mean)
        say(event="check", step=step, seconds=time.time() - t0, memory_gb=torch.cuda.max_memory_reserved() / 1e9, **mean)
        model.train()
    check(model, 0)
    history = GT.train(model, records, room.operators, steps=P["steps"], seed=P["seed"] + 3, chunk=0, steps_per_record=P["steps_per_record"], lr=P["lr"], lr_final=P["lr_final"], warmup=P["warmup"],
                       clip=P["clip"], normaliser="prediction", every_patch=True, places=True, by_light=True, shares=(P["bright"], P["turns"]), checkpoint=out / "generator_run.pt",
                       checkpoint_every=P["check_every"], on_checkpoint=check, log=lambda e: say(event="step", **{k: e[k] for k in ("step", "loss", "grad_norm", "load_seconds", "seconds")}))
    model.eval()
    GT.save(model, out / "generator.pt", dict(settings=P, frame=room.frame, patches=int(room.carrier.NP), check=best[-1]))
    say(event="done", seconds=time.time() - t0, steps=len(history), text=dining.bound())
    dining.end()


if __name__ == "__main__":
    main()
