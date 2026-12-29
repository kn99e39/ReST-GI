"""coupling_host.py [frames=N] [small=0.04]: where the host of a frame of the moving Dining Room is, beside the device.

A stage of a build (coflo.physical.stages) lasts on the device from one mark to the next: its kernels and, where the host is behind, the wait for the host. Here every stage
is given with the time that the host took to send it off (its own clock between the same marks, nothing awaited): a stage whose host time is near its device time is bound by
the host, and a faster kernel does not shorten it.

Then some frames with torch told to report every operation that waits for the device (torch.cuda.set_sync_debug_mode): the places in coflo that do, with how often a frame.
After such a wait the device has nothing to do until the host has sent the next launch.

Last, what the light that lands by direction on lobed patches (SplitField.landing, take) fills of its buffer [patches, direction nodes, spatial nodes, 3]: the share of the
patches, of their direction bins, of their direction nodes and of all places that hold anything, for every caller; and which way take brought it to the numbers of Columns
(coflo.transport.lobes.LitShare): over the lit nodes, by dense products after a look at the lit nodes, or by dense products without a look, and how often the look waited for the device."""
import collections
import json
import sys
import time
import traceback
import warnings

import dining                                                           # first
import numpy as np
import torch
from coflo.physical.stages import Stages
from profile_moving import path_of
from train import DEFAULTS

P = dict(frames=24, small=None, generator="C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt", warm=8, waits=3)
P.update({k: json.loads(v) if k != "generator" else v for k, v in (s.split("=", 1) for s in sys.argv[1:])})
from coflo.training.global_training import load
model, meta = load(P["generator"])
S = dict(DEFAULTS)
S.update({k: meta["settings"][k] for k in ("patch_size", "budget", "links", "rays")})
room = dining.Room(512, 512, S["patch_size"], S["budget"], log=lambda s: None).compile()
R = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
wait = torch.cuda.synchronize

host, lap, take, start = [], Stages.lap, Stages.take, Stages.start


def lap_with_host(self, name):
    now = time.perf_counter()
    host.append((name, now - getattr(self, "_host", now)))
    lap(self, name)
    self._host = time.perf_counter()


def start_with_host(self):
    start(self)
    self._host = time.perf_counter()


def made(self):
    init(self)
    self._host = time.perf_counter()


init = Stages.__init__
Stages.__init__, Stages.lap, Stages.start = made, lap_with_host, start_with_host


def frame(k):
    room.place(path_of(k, 40)); wait()
    host.clear()
    t = time.perf_counter()
    stages = R.update()
    sent = time.perf_counter() - t
    wait()
    whole = time.perf_counter() - t
    R.image(1, 1000 + k); wait()
    by = collections.defaultdict(float)
    for name, seconds in host:
        by[name] += seconds
    return {n: 1e3 * s for n, s in stages.items()}, {n: 1e3 * s for n, s in by.items()}, 1e3 * sent, 1e3 * whole


for k in range(-int(P["warm"]), 0):
    frame(k)
rows = [frame(k) for k in range(int(P["frames"]))]
names = list(rows[-1][0])
print(f"{len(R.coupling.rel.row):,} entries, small={P['small']}. {len(rows)} frames that run freely, medians (ms): stage: on the device / the host's own time to send it off")
for n in names:
    print(f"  {n:10s} {np.median([r[0][n] for r in rows]):7.2f} {np.median([r[1].get(n, 0.) for r in rows]):7.2f}")
three = lambda r, k: r[k]["coupling"] + r[k]["response"] + r[k]["generator"]
print(f"  coupling + response + generator {np.median([three(r, 0) for r in rows]):.2f} / {np.median([three(r, 1) for r in rows]):.2f};  the whole update: sent off after {np.median([r[2] for r in rows]):.1f} ms, "
      f"done after {np.median([r[3] for r in rows]):.1f} ms; device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
sys.stdout.flush()

seen = collections.Counter()


def show(message, category, filename, lineno, file=None, line=None):
    if "synchron" not in str(message).lower():
        return
    inside = [f for f in traceback.extract_stack() if "coflo" in f.filename.replace("\\", "/").split("/") and "coupling_host" not in f.filename]
    seen[" < ".join(f"{f.filename.replace(chr(92), '/').split('/coflo/')[-1]}:{f.lineno} {f.name}" for f in inside[-3:][::-1])] += 1


warnings.showwarning = show
warnings.simplefilter("always")
torch.cuda.set_sync_debug_mode("warn")
for k in range(int(P["frames"]), int(P["frames"]) + int(P["waits"])):
    room.place(path_of(k, 40))
    R.update()
torch.cuda.set_sync_debug_mode("default")
print(f"\noperations of a state build that wait for the device (calls a frame: where, innermost first), over {P['waits']} frames:")
for where, count in sorted(seen.items(), key=lambda x: -x[1]):
    print(f"  {count / int(P['waits']):6.1f}  {where}")
sys.stdout.flush()

import coflo.transport.split_states as SS
take, filled = SS.SplitField.take, collections.defaultdict(list)


def measured(self, landing):
    light, plan = landing
    who = traceback.extract_stack()[-2]
    full = light != 0
    node = full.flatten(2).any(2)                                       # [rows, direction nodes]
    bins = node.view(len(light), self.carrier.NB, -1).any(2)
    before = dict(way), plan.lit.waited, plan.lit.last
    out = take(self, landing)
    looked = plan.lit.last is not None and (way["looks"] > before[0]["looks"])
    filled[f"{who.filename.replace(chr(92), '/').split('/')[-1]} {who.name}"].append(
        (len(light), float(node.any(1).float().mean()), float(bins.float().mean()), float(node.float().mean()), float(full.float().mean()), float(node.sum(1).max()), float(bins.sum(1).float().max()),
         float(way["lit"] > before[0]["lit"]), float(looked and way["lit"] == before[0]["lit"]), float(not looked), plan.lit.waited - before[1]))
    return out


import coflo.transport.lobes as LO
way, add_lit, look = dict(lit=0, looks=0), LO.Columns.add_lit, LO.LitShare.__call__


def counted_add(self, *a, **k):
    way["lit"] += 1
    return add_lit(self, *a, **k)


def counted_look(self, place):
    way["looks"] += 1
    return look(self, place)


LO.Columns.add_lit, LO.LitShare.__call__ = counted_add, counted_look
SS.SplitField.take = measured
for k in range(60, 60 + int(P["waits"])):
    room.place(path_of(k % 40, 40))
    R.update()
print(f"\nlight that lands by direction on lobed patches, over {P['waits']} frames. caller: calls a frame; patches a call; share that holds anything of the patches, of their direction bins, of their direction nodes, "
      "of all places; the most direction nodes and bins of a patch; calls a frame that went over the lit nodes, by dense products after a look, by dense products without a look; looks a frame that waited for the device")
for who, rows in filled.items():
    m = np.array(rows)
    w = m[:, 0] / m[:, 0].sum()
    print(f"  {who:40s} {len(rows) / int(P['waits']):5.1f} {np.median(m[:, 0]):7.0f}   {m[:, 1] @ w:.3f} {m[:, 2] @ w:.4f} {m[:, 3] @ w:.4f} {m[:, 4] @ w:.5f}   {m[:, 5].max():.0f} {m[:, 6].max():.0f}"
          f"   {m[:, 7].sum() / int(P['waits']):.1f} {m[:, 8].sum() / int(P['waits']):.1f} {m[:, 9].sum() / int(P['waits']):.1f}   {m[:, 10].sum() / int(P['waits']):.1f}")
dining.end()
