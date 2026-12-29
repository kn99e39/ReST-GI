"""scout_selective.py out.npz [small=0.04] [base=6] [far=24] [frames=48]: what of a composition of the moving Dining Room is another one after an edit.

The steps of coflo.transport.compose.coflo_total, each quantity by itself, at a reference placement (frame ``base`` of profile_moving.path_of) and at others:
the same once more (what two builds differ by), the next frame, back again, a frame far away, and the same two with one group moving alone. For every quantity

    s   the source state (its seed held)            q = S s            E1 = C q          E = generator(geometry, s)       c  the chains' arrivals
    G = S (E1 + c + E)       CG = C G       X = q + G  (what the last coupling sends)       Y = C X = E1 + C G       R  the read state, assembled

per patch the sums of squares of its numbers at the two placements and of their difference, and how many of its numbers differ at all; for the link entries who is
kept, new and gone (by the bits of an entry without its owner), per patch as receiver and as sender; E1' - E1 taken apart into C_kept (q' - q), C_new q' and C_gone q
with what is left of it; and what the generator's latent does. Nothing is tabulated here: scout_selective_tables.py reads the file.

The room as it is fills the card (11.6 of 11.9 GiB that torch may take): no state stays on the device beside the two that a coupling works on, the reference lies in
files beside the output (removed at the end) and is read through the page cache, and what E1' - E1 leaves is added up on the host."""

import gc
import json
import shutil
import sys
import time
from pathlib import Path

import dining                                                           # first
import numpy as np
import torch
from coflo.physical.interop import release_device_memory
from coflo.training.global_training import load
from coflo.transport.compose import _Chains
from coflo.transport.readout import assembled
from coflo.transport.split_states import INCIDENT, OUTGOING, SplitField
from profile_moving import path_of

GENERATOR = "C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt"
P = dict(dict(small=None, base=6, far=24, frames=48, tags="twice,next,back,far,one_next,one_far"), **{k: v if k == "tags" else json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])})
wait, t0 = torch.cuda.synchronize, time.time()


def say(text):
    print(f"[{time.time() - t0:6.1f} s] {text}", flush=True)


def pieces(x):
    """[(patches, their rows [n, numbers])] of a split state, of a read state on split rows, or of [NP, ..] numbers."""
    if isinstance(x, torch.Tensor):
        return [(torch.arange(len(x), device="cuda"), x.reshape(len(x), -1))]
    if hasattr(x, "readout"):
        r = x.readout
        if x.base is not None or x.numbers is None:
            raise NotImplementedError("a read state with domain rows, or one whose direction nodes are written")
        return [(r.flat_patch, x.flat.reshape(len(r.flat_patch), -1))] + [(lobe.patches, z.reshape(len(lobe), -1)) for lobe, z in zip(r.lobes, x.numbers)]
    if x.full is not None:
        raise NotImplementedError("full patches")
    split = x.split
    return [(split.flat_patches, x.flat.reshape(len(split.flat_patches), -1))] + [(p.patches, z.reshape(len(p), -1)) for p, z in zip(split.parts, x.held)]


def sums(NP, new, old=None, chunk=1 << 25):
    """[4, NP] (float64, host): per patch the sums of squares of new, of old and of new - old, and the number of values that differ. old: the rows on the host."""
    out = torch.zeros((4, NP), dtype=torch.float64, device="cuda")
    for k, (patches, x) in enumerate(new):
        n, per = x.shape
        for a in range(0, n, max(1, chunk // max(per, 1))):
            at = slice(a, a + max(1, chunk // max(per, 1)))
            xs = x[at].to("cuda").double()
            out[0].index_add_(0, patches[at], xs.pow(2).sum(1))
            if old is not None:
                ys = old[k][at].to("cuda").double()
                out[1].index_add_(0, patches[at], ys.pow(2).sum(1))
                out[2].index_add_(0, patches[at], (xs - ys).pow(2).sum(1))
                out[3].index_add_(0, patches[at], (xs != ys).sum(1).double())
    return out.cpu().numpy()


def level(NP, area, new):
    """[NP]: the square of the level that a patch would have at the mean of the patches that hold the same kind of numbers: for every piece of the state the sum of the
    rows' norms over the sum of their areas, times the patch's area; the squares of the pieces of a patch add up."""
    out = torch.zeros(NP, dtype=torch.float64, device="cuda")
    for patches, x in new:
        if len(patches):
            norm = torch.cat([x[a:a + 64].double().pow(2).sum(1) for a in range(0, len(x), 64)]).sqrt()
            out.index_add_(0, patches, (norm.sum() / area[patches].sum() * area[patches]) ** 2)
    return out.cpu().numpy()


MIX = (-0x61C8864680B583EB, -0x3D4D51C2D82B14B1, 0x165667B19E3779F9, 0x27D4EB2F165667C5)       # odd 64-bit numbers, as int64


def entry_hash(data):
    """[entries] int64: the bits of an entry without its owner (column 4), mixed."""
    h = torch.zeros(len(data), dtype=torch.int64, device=data.device)
    for k in (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11):
        h = (h ^ (data[:, k].long() & 0xffffffff)) * MIX[k % 4] + k
        h = h ^ (h >> 29)
    return h


def apply_rows(C, rows, outgoing, unread=None):
    """C of these entries alone ([n, 12] int32) on an outgoing state, with the tables of the present poses: a new incident state."""
    rel = C.rel
    data, count = rel.data, rel.count
    rel.data, rel.count = rows, len(rows)
    try:
        return C.apply(outgoing, None, unread=unread)
    finally:
        rel.data, rel.count = data, count


class Source:
    def __init__(self, moments):
        self.moments = moments


class Kept:
    """The rows of the reference's states, in files of a folder: name -> the pieces as tensors on the host that read the files."""

    def __init__(self, folder):
        self.folder, self.names, self.other = Path(folder), {}, {}
        self.folder.mkdir(parents=True, exist_ok=True)

    def put(self, name, rows):
        for k, (_, x) in enumerate(rows):
            np.save(self.folder / f"{name}_{k}.npy", x.cpu().numpy())
        self.names[name] = len(rows)

    def __getitem__(self, name):
        if name in self.other:
            return self.other[name]
        return [torch.from_numpy(np.load(self.folder / f"{name}_{k}.npy", mmap_mode="r+")) for k in range(self.names[name])]

    def __setitem__(self, name, value):
        self.other[name] = value

    def values(self, name):
        """A state's values [n, 3] on the device, as the state holds them."""
        rows = [x.reshape(-1, 3) for x in self[name]]
        out, at = torch.empty((sum(map(len, rows)), 3), dtype=torch.float32, device="cuda"), 0
        for x in rows:
            for k in range(0, len(x), 1 << 24):
                some = x[k:k + (1 << 24)]
                out[at + k:at + k + len(some)] = some.to("cuda")
            at += len(x)
        return out

    def remove(self):
        shutil.rmtree(self.folder, ignore_errors=True)


def main():
    out_path = sys.argv[1]
    model, meta = load(GENERATOR)
    S = meta["settings"]
    room = dining.Room(512, 512, S["patch_size"], S["budget"], log=say).compile()
    r = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
    car, C, K, states = room.carrier, r.coupling, r.factors, r.states
    NP, NB, split, rel, ex = int(car.NP), int(car.NB), r.states.split, r.coupling.rel, r.coupling.exposure
    area = car.patch_area.double()
    say(f"{NP} patches, {rel.count:,} entries, flat {len(split.flat_patches)}, parts {[(len(p), p.op.numbers) for p in split.parts]}, chains {len(r.chains.patches)}")
    got, ref = {}, Kept(Path(out_path).with_suffix(".reference"))
    used = lambda: f"{torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB"
    say(f"held on the device before the first state: {used()}")

    def frame(tag, v, store=False):
        """The composition at the placement v. store: it is the reference from here on; else it is compared with the reference."""
        room.place(v)
        t = time.time()
        report = C.update()[0]
        r._relation_revision, r.chains.revision = car.pose_revision, None
        geometry = C.patch_geometry(*r.local)
        chain = _Chains(r.chains, car, None, True, r.read)
        o = {"v": np.array(v), "links": np.array([report[k] for k in ("moved_surfaces", "leaves", "leaves_rebuilt", "leaves_reevaluated", "leaves_kept", "entries", "entries_kept", "entries_new")])}
        o["pose"], o["centre"] = np.stack([pose.numpy().reshape(4, 4) for pose, _ in car.world]), room.centres().cpu().numpy()
        if ex is not None:
            o["cover_count"] = np.asarray(ex.counts).copy()
            code = torch.zeros(NP, dtype=torch.float64, device="cuda")
            if len(ex.partial):
                weight = torch.arange(1, ex.grid ** 2 + 1, dtype=torch.float64, device="cuda").sqrt()
                code[ex.partial] = (ex.e.view(len(ex.partial), -1).double() * weight).sum(1)
            o["cover_code"] = code.cpu().numpy()

        def emit(name, x):
            rows = pieces(x)
            if store:
                ref.put(name, rows)
                o[name + "/sums"] = sums(NP, rows)
                o[name + "/scene2"] = level(NP, area, rows)
            else:
                o[name + "/sums"] = sums(NP, rows, ref[name])

        # ---- the source state, the generator's latent
        s = r.points.add(r.adapter, states.incident(moments=True), r.seed, chain.rows)
        emit("s", s)
        emit("moments", s.moments.view(NP, -1))
        o["received"] = s.received.cpu().numpy()
        before = K.token.clone()
        K.follow(geometry)
        renewed = (K.token != before).any(1)
        o["renewed"], o["token_change"] = renewed.cpu().numpy(), K.change.cpu().numpy()
        m = s.moments.view(NP, NB, 5, 3).float().permute(0, 3, 1, 2).reshape(NP, 3, -1, 1)
        u = torch.matmul(K.c, m)
        g = torch.matmul(K.Q, u).sum(0, keepdim=True)
        z = torch.matmul(K.receive, g)
        o["g"], o["z"] = g.double().cpu().numpy().reshape(3, -1), z.cpu().numpy().reshape(NP, -1)
        if store:
            ref["gen"] = dict(c=K.c.clone(), Q=K.Q.clone(), receive=K.receive.clone(), m=m.clone(), u=u.clone(), g=g.clone(), z=z.clone())
        else:
            A = ref["gen"]
            norm = lambda x: float(torch.linalg.vector_norm(x.double()))
            parts = dict(whole=g - A["g"], by_moments=torch.matmul(K.Q, torch.matmul(K.c, m - A["m"])).sum(0), by_c=torch.matmul(K.Q, torch.matmul(K.c - A["c"], A["m"])).sum(0),
                         by_Q=torch.matmul(K.Q - A["Q"], A["u"]).sum(0))
            o["g_change"] = np.array([norm(A["g"])] + [norm(parts[k]) for k in ("whole", "by_moments", "by_c", "by_Q")])
            per = lambda x: torch.linalg.vector_norm(x.double().reshape(NP, -1), dim=1).cpu().numpy()
            o["z_change"] = np.stack([per(A["z"]), per(z - A["z"]), per(torch.matmul(K.receive, g - A["g"])), per(torch.matmul(K.receive - A["receive"], A["g"]))])
        moments, received = s.moments, s.received
        with chain.off(s):
            q = states.respond(s)
        del s, m, u
        emit("q", q)

        # ---- the first coupling and its entries
        E1 = C.apply(q)
        emit("E1", E1)
        at_rest = q.values.cpu()                                            # the device is left to the two states of a coupling, here and below
        del q
        data = rel.data[:rel.count]
        hB = entry_hash(data)
        rp, sp = torch.div(data[:, 0], NB, rounding_mode="floor"), torch.div(data[:, 1], NB, rounding_mode="floor")
        count = lambda index, mask=None: torch.bincount((index if mask is None else index[mask]).long(), minlength=NP).cpu().numpy()
        o["entries"] = np.array(rel.count)
        if store:
            ref["hash"], ref["rp"], ref["sp"], ref["data"] = hB.cpu(), rp.cpu(), sp.cpu(), data.cpu()
            o["as_receiver"], o["as_sender"] = count(rp), count(sp)
            kept = gone = None
            del hB
        else:
            before = ref["hash"].to("cuda")
            kept, gone = torch.isin(hB, before), ~torch.isin(before, hB)
            del hB, before
            rpA, spA = ref["rp"].to("cuda"), ref["sp"].to("cuda")
            o["as_receiver"], o["as_sender"] = np.stack([count(rp, kept), count(rp, ~kept), count(rpA, gone)]), np.stack([count(sp, kept), count(sp, ~kept), count(spA, gone)])
            o["entry_counts"] = np.array([int(kept.sum()), int((~kept).sum()), int(gone.sum())])
            # E1' - E1 = C_kept (q' - q) + C_new q' - C_gone q; C_kept (q' - q) is C (q' - q) without C_new (q' - q): no copy of the kept entries is made
            of = lambda values: sums(NP, pieces(SplitField(split, *INCIDENT, values=values)))[0]
            outgoing = lambda values: SplitField(split, *OUTGOING, values=values)
            rest = ref.values("E1").neg_().add_(E1.values)
            parts = [of(rest)]
            rest, held = rest.cpu(), E1.values.cpu()
            del E1
            release_device_memory()
            new_rows, gone_rows = data[~kept].contiguous(), ref["data"][gone.cpu()].to("cuda").contiguous()
            dq = outgoing(ref.values("q").neg_())
            dq.values.add_(at_rest.to("cuda"))                                  # q' - q
            whole = C.apply(dq).values.cpu()
            x = apply_rows(C, new_rows, dq).values
            del dq
            x.neg_().add_(whole.to("cuda"))                                     # C_kept (q' - q)
            del whole
            parts.append(of(x)); rest.sub_(x.cpu()); del x
            x = apply_rows(C, new_rows, outgoing(at_rest.to("cuda"))).values
            parts.append(of(x)); rest.sub_(x.cpu()); del x
            x = apply_rows(C, gone_rows, outgoing(ref.values("q"))).values
            parts.append(of(x)); rest.add_(x.cpu()); del x, new_rows, gone_rows
            o["E1/parts"] = np.stack(parts + [of(rest)])                        # whole, kept, new, gone, what is left
            del rest
        if store:
            held = E1.values.cpu()
            del E1
        release_device_memory()

        # ---- the generator's state, the chains, the second response and coupling
        E = K.incident(geometry, Source(moments))
        emit("E", E)
        r.chains.trace(received=received)
        c = states.incident()
        r.chains.incident(c, events=1)
        emit("c", c)
        E.values.add_(c.values)
        del c
        E.values.add_(held.to("cuda"))
        del held
        G = states.respond(E)
        del E
        emit("G", G)
        release_device_memory()
        CG = C.apply(G, None, unread=chain.unread)
        emit("CG", CG)
        del CG
        G.values.add_(at_rest.to("cuda"))
        del at_rest
        G.dark = None
        emit("X", G)
        release_device_memory()
        Y = C.apply(G, None, unread=chain.unread)
        del G
        emit("Y", Y)
        if not store:                                                       # whom a change of the senders reaches
            touched = {}
            for name in ("q", "X"):
                a, b, d, n = o[name + "/sums"]
                rel_change = np.sqrt(d / np.maximum(np.maximum(a, b), 1e-300))
                for limit in (-1, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1):
                    mask = torch.as_tensor(n > 0 if limit < 0 else rel_change > limit, device="cuda")
                    reach = torch.zeros(NP, dtype=torch.bool, device="cuda")
                    reach[rp[kept & mask[sp.long()]].long()] = True
                    structure = torch.zeros(NP, dtype=torch.bool, device="cuda")
                    structure[rp[~kept].long()] = True
                    structure[rpA[gone].long()] = True
                    touched[f"{name}/{limit:g}"] = np.stack([mask.cpu().numpy(), reach.cpu().numpy(), structure.cpu().numpy()])
            o.update({"touched/" + k: v for k, v in touched.items()})
        del data, rp, sp, kept, gone
        R = r.read.respond(Y)
        del Y
        if ex is not None:
            R.expose(ex)
        assembled(R)
        emit("R", R)
        r.hold(R, chains=True)
        wait()
        got.update({f"{tag}/{k}": v for k, v in o.items()})
        say(f"{tag}: {time.time() - t:.1f} s, links {report['entries_kept']:,} kept of {report['entries']:,}, renewed {int(renewed.sum())}, device {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB at most, {used()} now")
        gc.collect()
        release_device_memory()
        return R

    base, n = int(P["base"]), int(P["frames"])
    at = lambda k: path_of(k, n)
    one = lambda k: [at(k)[0], *at(base)[1:]]
    for k in range(base - 3, base + 1):                                     # the production path first
        room.place(at(k)); r.update(); wait()
        if k == base:                                                       # (an image may write the direction nodes of the state)
            made = pieces(r.state)
            got["production/R"] = sums(NP, made)
            production = [v.cpu() for _, v in made]
            del made
        r.image(1, k); wait()
    r.state = None
    gc.collect()
    release_device_memory()
    say(f"held on the device after {4} frames of the renderer: {used()}; at most {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB, reserved at most {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB")
    R = frame("reference", at(base), store=True)
    got["production/R_against"] = sums(NP, pieces(R), production)
    del R, production
    places = dict(twice=at(base), next=at(base + 1), back=at(base), far=at(base + int(P["far"])), one_next=one(base + 1), one_far=one(base + int(P["far"])))
    for tag in P["tags"].split(","):
        frame(tag, places[tag])
    gc.collect()
    ref.remove()
    # what belongs to the patches
    got["area"], got["surface"] = car.patch_area.cpu().numpy(), car.patch_surface.cpu().numpy()
    got["names"] = np.array([s.shape_id for s in car.specs])
    got["group"], got["groups"] = room.groups.patch_group.cpu().numpy(), np.array([f"{g['bsdf']}:{g['id']}" for g in room.groups.info])
    got["flat"], got["unread"] = split.flat.cpu().numpy(), r.chains.unread.cpu().numpy()
    numbers = np.zeros((2, NP))
    for nodes, row in zip((INCIDENT, OUTGOING), numbers):
        row[split.flat_patches.cpu().numpy()] = nodes[0] ** 2 * 3
        for part in split.parts:
            row[part.patches.cpu().numpy()] += part.numbers(nodes[1]) * nodes[0] ** 2 * 3
    got["numbers"] = numbers
    got["settings"] = np.array(json.dumps(dict(P, generator=GENERATOR, settings=S)))
    np.savez_compressed(out_path, **got)
    say(dining.bound())
    dining.end()


if __name__ == "__main__":
    main()
