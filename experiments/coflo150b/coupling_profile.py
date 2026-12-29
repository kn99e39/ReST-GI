"""coupling_profile.py [frames=N] [small=0.04] [kinds=1] [order=1] [generator=path|none]: what the composition of a frame of the moving Dining Room costs on the states, taken apart.

First the stages as the renderer tells them, the frames running freely (medians; what profile_moving.py measures). Then the same frames with every named step and every kernel awaited, as a
tree: a step under the step that called it, ms a frame with what it calls and its own, calls a frame. Awaited steps add up to more than a frame that runs freely.

kinds=1   the entries of the relation by the kind of their sender and of their receiver, and what kernel ``apply`` takes for each kind alone (a copy of those entries, awaited)
order=1   the same kernel on a copy of all entries in another order: by receiver, by sender, by receiver's kind"""
import collections
import json
import sys
import time

import dining                                                           # first
import numpy as np
import torch
import coflo.transport.coupling_kernel as CK
import coflo.transport.delta_chains as DC
import coflo.transport.direct_source as DS
import coflo.transport.exposure as EX
import coflo.transport.kept_factors as KF
import coflo.transport.link_coupling as LC
import coflo.transport.lobes as L
import coflo.transport.split_states as SS
from coflo.physical.cuda_kernel import Kernel, on_host
from profile_moving import path_of
from train import DEFAULTS

P = dict(frames=12, small=None, kinds=0, order=0, generator="C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt", warm=8)
P.update({k: json.loads(v) if k != "generator" else v for k, v in (s.split("=", 1) for s in sys.argv[1:])})
wait, acc, stack = torch.cuda.synchronize, collections.defaultdict(lambda: [0, 0., 0., 0.]), []
peak, afresh = torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats


def timed(f, name):
    """f with its time under the steps that called it. name: a text, or a function of the arguments that gives one."""
    def g(*a, **kw):
        label = name if isinstance(name, str) else name(*a, **kw)
        wait()
        if stack:
            stack[-1][2] = max(stack[-1][2], peak())
        afresh(); t = time.perf_counter(); stack.append([label, 0., 0.])
        try:
            return f(*a, **kw)
        finally:
            wait(); d = time.perf_counter() - t
            key = " > ".join(s[0] for s in stack); _, inner, most = stack.pop()
            most = max(most, peak()); afresh()
            if stack:
                stack[-1][1] += d; stack[-1][2] = max(stack[-1][2], most)
            x = acc[key]
            x[0] += 1; x[1] += d - inner; x[2] += d; x[3] = max(x[3], most)
    return g


S = dict(DEFAULTS)
if P["generator"] == "none":
    from coflo.transport.generator import GlobalGenerator
    torch.manual_seed(1)
    model = GlobalGenerator().to("cuda").eval()
else:
    from coflo.training.global_training import load
    model, meta = load(P["generator"])
    S.update({k: meta["settings"][k] for k in ("patch_size", "budget", "links", "rays")})
room = dining.Room(512, 512, S["patch_size"], S["budget"], log=lambda s: None).compile()
R = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
N, split = int(P["frames"]), R.states.split
print(f"{room.carrier.NP} patches: {len(split.flat_patches)} flat, {len(split.full_patches)} full, {len(split.lobed_patches)} lobed; parts (patches, numbers, leaving, form): "
      f"{[(len(p), p.op.numbers, p.op.leaving, type(p.op).__name__) for p in split.parts]}; chain surfaces {0 if R.chains is None else len(R.chains.patches)} patches")


def frame(k):
    room.place(path_of(k, 40)); wait()
    stages = R.update(); wait()
    R.image(1, 1000 + k); wait()
    return {n: 1e3 * s for n, s in stages.items()}


for k in range(-int(P["warm"]), 0):
    frame(k)
driver = lambda: torch.cuda.memory_stats()["reserved_bytes.all.allocated"] / 1e9             # what torch has asked the driver for so far
import coflo.physical.interop as IO
import coflo.transport.compose as CP
room_made, seen = IO.make_room, []


def make_room(wanted):
    seen.append((torch.cuda.mem_get_info()[0] / 1e9, torch.cuda.memory_reserved() / 1e9, torch.cuda.memory_allocated() / 1e9))
    return room_made(wanted)


CP.make_room = IO.make_room = make_room
asked, rows = [], []
for k in range(N):
    before = driver()
    rows.append(frame(k))
    asked.append(driver() - before)
print(f"device memory that torch asks the driver for anew in a frame: median {np.median(asked):.2f} GB, most {max(asked):.2f} GB; left on the device after a frame {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
calls = len(seen) // (N + int(P["warm"]))
print("where the composition asks whether memory is to be given back (left on the device, held by torch, in use by torch; GB, medians): "
      + "; ".join("{:.2f}, {:.2f}, {:.2f}".format(*np.median(np.array(seen[-N * calls:]).reshape(N, calls, 3)[:, k], 0)) for k in range(calls)))
print(f"{len(R.coupling.rel.row):,} entries. Stages of {N} frames that run freely, medians (ms): " + ", ".join(f"{n} {np.median([r[n] for r in rows]):.1f}" for n in rows[-1])
      + f"; coupling + response + generator {np.median([r['coupling'] + r['response'] + r['generator'] for r in rows]):.1f}; device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
sys.stdout.flush()

# ---------------------------------------------------------------------------------------------------- every step awaited
shape = lambda x: "x".join(str(n) for n in x.shape)
WRAP = ((LC.LinkCoupling, ("apply", "patch_geometry")), (DS.DirectSource, ("add",)), (DC.DeltaChains, ("trace", "incident")),
        (SS.SplitResponse, ("respond", "global_incident")), (SS.SplitReadout, ("respond",)), (SS.SplitReadField, ("assemble", "expose")), (SS.SplitField, ("take", "landing", "marginal")),
        (SS.Modes, ("directed", "flat")), (CK.SplitCoupling, ("_tables", "_sent", "_layout", "_cover", "_lobes", "_leaving", "apply")), (CK._Mix, ("__init__", "__call__")), (CK._Leaving, ("__init__",)),
        (KF.KeptFactors, ("follow", "incident", "_make")), (L.Columns, ("table", "encode", "add", "arranged", "from_modes", "from_waves")), (L.Mirror, ("arranged", "rest", "table", "from_modes")),
        (L.Weigh, ("__init__", "some", "other")), (EX.Exposure, ("cell_means", "operator")))
CP._trim = timed(CP._trim, "_trim")
IO.release_device_memory = timed(IO.release_device_memory, "release_device_memory")
for owner, names in WRAP:
    for name in names:
        if name in owner.__dict__:
            setattr(owner, name, timed(owner.__dict__[name], f"{owner.__name__}.{name}"))
L.Weigh.__call__ = timed(L.Weigh.__call__, lambda self, source, target, add=False: f"Weigh {self.jobs} jobs x {source.shape[1]} numbers, {self.product.shape[1] // 3} -> {self.rows}")
call = Kernel.__call__
Kernel.__call__ = lambda self, lanes, *a: timed(call, f"kernel {self.name}")(self, lanes, *a)
for name in ("zeros", "empty"):
    make = getattr(torch, name)
    setattr(torch, name, (lambda make, name: lambda *a, **kw: timed(make, name)(*a, **kw) if stack else make(*a, **kw))(make, name))
t0 = time.perf_counter()
for k in range(N, 2 * N):
    frame(k)
print(f"\n{1e3 * (time.perf_counter() - t0) / N:.0f} ms a frame with every step awaited. ms a frame: with what it calls / own; calls a frame; the most that torch had in use in it (GB)")
for key in sorted(acc):
    n, own, whole, most = acc[key]
    if 1e3 * whole / N >= .15:
        names = key.split(" > ")
        print(f"  {'  ' * (len(names) - 1) + names[-1]:92s} {1e3 * whole / N:8.2f} {1e3 * own / N:8.2f}   {n / N:6.1f}   {most / 1e9:6.2f}")
print(f"the places of the entries were laid out {getattr(getattr(R.coupling, '_kernel', None), 'layouts', '?')} times in {2 * N + int(P['warm'])} frames")
sys.stdout.flush()

# ---------------------------------------------------------------------------------------------------- the entries by kind
if P["kinds"] or P["order"]:
    kernel, held = R.coupling._kernel, []
    apply = CK.SplitCoupling.apply

    def keep(self, outgoing, incident, unread=None, over=False):
        twin = outgoing.like([outgoing.values.clone()])
        twin.dark = outgoing.dark
        held.append((twin, unread, over))
        return apply(self, outgoing, incident, unread, over)
    CK.SplitCoupling.apply = keep
    frame(2 * N)
    CK.SplitCoupling.apply = apply
    R.state = R.factors = R.points = R.chains = R.read = None           # (the room for the copies of the entries)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    rel, NB, NP, dev = R.coupling.rel, room.carrier.NB, room.carrier.NP, room.carrier.device
    rows = CK.entry_rows(rel)
    rp, sp, level = (rows[:, 0] // NB).long(), (rows[:, 1] // NB).long(), rows[:, 3] >> 16
    kind = torch.zeros(NP, dtype=torch.long, device=dev)                # 0 flat, 1 full, 2 lobed with columns alone, 3 lobed with direction nodes
    kind[split.full_patches] = 1
    kind[split.lobed_patches] = 2
    for part in split.parts:
        if not isinstance(part.op, L.Columns):
            kind[part.patches] = 3
    names, wide = ("flat", "full", "columns", "nodes"), level < len(kernel.levels)
    entries = CK.entry_rows
    print(f"device memory in use before the copies: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def run(some, outgoing, unread, over, times=5):
        """ms of one kernel ``apply`` over these entries (a copy that lies together), the median of some launches."""
        CK.entry_rows = lambda rel: some
        took, incident = [], None
        for _ in range(times):
            incident = None
            incident = SS.SplitField.unset(split, SS.INCIDENT)
            acc.clear()
            apply(kernel, outgoing, incident, unread, True)
            took.append(1e3 * sum(v[2] for k, v in acc.items() if k.endswith("kernel apply")))
        CK.entry_rows = entries
        return float(np.median(took))

    def ordered(key):
        order = torch.argsort(key, stable=True)
        del key
        return rows[order].contiguous()

    for number in range(len(held)):
        outgoing, unread, over = held[number]
        held[number] = None
        dark = torch.zeros(NP, dtype=torch.bool, device=dev) if outgoing.dark is None else outgoing.dark
        blind = torch.zeros(NP, dtype=torch.bool, device=dev) if unread is None else unread
        live = ~dark[sp] & ~blind[rp]
        print(f"\ncoupling {number + 1}: {len(rows):,} entries, {int(live.sum()):,} between a sender that holds light and a receiver that is read; all of them {run(rows, outgoing, unread, over):.2f} ms")
        if P["kinds"]:
            print("  sender (cell) -> receiver: entries, ms alone, ns an entry")
            total = 0.
            for s in range(4):
                for cell in (True, False):
                    for r in range(4):
                        on = live & (kind[sp] == s) & (kind[rp] == r) & (wide == cell)
                        count = int(on.sum())
                        if count:
                            ms = run(rows[on].contiguous(), outgoing, unread, over)
                            total += ms
                            print(f"    {names[s]:8s} ({'wide' if cell else 'fine'}) -> {names[r]:8s} {count:11,} {ms:7.2f} {1e6 * ms / count:7.2f}")
            print(f"    dead entries {int((~live).sum()):,}: {run(rows[~live].contiguous(), outgoing, unread, over):.2f} ms;   the kinds alone add up to {total:.2f} ms")
        if P["order"]:
            dear = live & (kind[sp] >= 2) & (~wide | (kind[sp] == 3))                  # entries that go through the numbers of their sender
            far, code = 1 << 62, lambda k: rows[:, k].long() % (1 << 20)
            print(f"  entries that go through the numbers of a lobed sender: {int(dear.sum()):,}; alone {run(rows[dear].contiguous(), outgoing, unread, over):.2f} ms, the others alone {run(rows[~dear].contiguous(), outgoing, unread, over):.2f} ms")
            for name, key in (("those last, as they lie", lambda: dear.long()), ("those last, by sender", lambda: torch.where(dear, far + rows[:, 1].long() * (1 << 20) + code(3), 0)),
                              ("those last, by the sender's patch", lambda: torch.where(dear, far + sp, 0)), ("those last, by the sender's patch and cell", lambda: torch.where(dear, far + sp * (1 << 20) + code(3), 0)),
                              ("by receiver", lambda: rows[:, 0].long() * (1 << 20) + code(2)), ("by sender", lambda: rows[:, 1].long() * (1 << 20) + code(3)), ("by the receiver's patch", lambda: rp), ("by the sender's patch", lambda: sp),
                              ("by the kinds, receiver first", lambda: (kind[rp] * 4 + kind[sp]) * 2 + wide), ("by the kinds, then receiver", lambda: ((kind[rp] * 4 + kind[sp]) * 2 + wide) * (1 << 40) + rows[:, 0].long()),
                              ("by the receiver's kind, then sender", lambda: kind[rp] * (1 << 50) + rows[:, 1].long() * (1 << 20) + code(3)), ("live first", lambda: (~live).long())):
                some = ordered(key())
                print(f"  entries {name}: {run(some, outgoing, unread, over):.2f} ms")
                del some
        del outgoing
dining.end()
