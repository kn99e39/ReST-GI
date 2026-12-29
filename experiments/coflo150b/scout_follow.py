"""scout_follow.py out.json [small=0.04] [frames=16] [first=0] [spp=4] [own=0.003,0.01,0.03] [scene=0.01] [host=1]: what an image loses when the last coupling of a
frame is brought up to date only for the senders that have moved.

A selective composition would keep Y = C X_kept between the frames, X_kept the state that each sender had when it was last carried through C, and add
C_kept (X - X_kept) for the senders that have moved by more than a limit, C_new X_kept and - C_gone X_kept. What it then holds is C of the present poses applied to
X_kept, and that is computed here outright, with one coupling over all entries, along consecutive frames of the motion (profile_moving.path_of, all five groups):
no selective coupling exists yet. A sender is carried again

  own      when its rows differ from the kept ones by more than the limit times the kept rows' own norm
  scene    when they differ by more than the limit times the level of a patch of its kind and area at the scene's mean (scout_lib.level, of the first frame)

and never compared with the frame before, so what a kept row is off by does not add up. Everything before the last coupling (source, generator, first coupling,
chains, second response) is that of the frame itself. Told for every frame and limit: the senders carried and the entries that leave them, the image against the
exact one of the same camera samples (relative L2 of 8 x 8 blocks, light) and both against the path-traced frame of WL150's movie. host=1: the kept states wait
on the host (the room as it is fills the card)."""

import json
import sys
import time

import dining                                                           # first
import numpy as np
import torch
from coflo.training.global_training import load
from coflo.transport.split_states import OUTGOING, SplitField
from profile_moving import path_of
from scout_lib import blocks, camera_pass, level, pieces, read, senders, sums, take

GENERATOR = "C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt"
MOVIE = "C:/Projects/ReST-GI/results/coflo150/movie.npz"
P = dict(dict(small=None, frames=16, first=0, spp=4, own="0.003,0.01,0.03", scene="0.01", host=0), **{k: v if k in ("own", "scene") else json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])})
wait, t0 = torch.cuda.synchronize, time.time()


def say(text):
    print(f"[{time.time() - t0:6.1f} s] {text}", flush=True)


def main():
    model, meta = load(GENERATOR)
    S = meta["settings"]
    room = dining.Room(512, 512, S["patch_size"], S["budget"], log=say).compile()
    r = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
    car, K = room.carrier, r.factors
    NP, NB, split, rel, area = int(car.NP), int(car.NB), r.states.split, r.coupling.rel, car.patch_area.double()
    traced = np.load(MOVIE)["traced"]
    limits = [("own", float(t)) for t in P["own"].split(",") if t] + [("scene", float(t)) for t in P["scene"].split(",") if t]
    kept, rows, shape = {}, [], lambda x: x.float().cpu().numpy().reshape(512, 512, 3).astype(np.float64)
    here = (lambda x: x.cpu()) if P["host"] else (lambda x: x)
    for k in range(-2, int(P["frames"])):
        frame = int(P["first"]) + max(k, 0)
        room.place(path_of(frame, 48))
        X, incident, chain, seen = senders(r)
        g = torch.matmul(K.Q, torch.matmul(K.c, seen["moments"])).sum(0, keepdim=True)
        z = torch.matmul(K.receive, g).reshape(NP, -1)
        sp = torch.div(rel.data[:rel.count, 1], NB, rounding_mode="floor").long()
        leaving = torch.bincount(sp, minlength=NP).double()
        del sp
        R = read(r, X, incident, chain)
        exact_R = [v.cpu() for _, v in pieces(R)]
        del R
        base, records, camera = camera_pass(r, int(P["spp"]), 1000 + frame)
        H = camera.read(records, r.state)
        exact, exact_H = shape(base + H), shape(H)
        if k < 0:                                                           # (the first frames do not count)
            del X, incident
            continue
        if k == 0:
            scene = level(NP, area, pieces(X))
            for name in limits:
                kept[name] = here(X.values.clone())
        row = dict(frame=frame, entries=int(rel.count), entries_new=int(seen["report"]["entries_new"]), g=g.reshape(-1).double().cpu().tolist(), limits={},
                   exact=dict(zip(("blocks_traced", "light_traced"), blocks(exact, traced[frame].astype(np.float64)))))
        row["z"] = z.cpu().numpy()
        values = here(X.values)
        del X
        for name in limits:
            kind, t = name
            new = SplitField(split, *OUTGOING, values=values.to("cuda"))
            old = SplitField(split, *OUTGOING, values=kept[name].to("cuda"))
            d = sums(NP, pieces(new), pieces(old))
            mask = d[2].sqrt() > t * (d[1].sqrt() if kind == "own" else scene)
            take(mask, pieces(new), pieces(old))
            del new
            R = read(r, old, incident, chain)
            e = sums(NP, pieces(R), exact_R)
            got_H = shape(camera.read(records, R))
            del R
            kept[name] = here(old.values)
            del old
            a, b = blocks(shape(base) + got_H, exact), blocks(shape(base) + got_H, traced[frame].astype(np.float64))
            row["limits"][f"{kind} {t:g}"] = dict(senders=int(mask.sum()), entries=float(leaving[mask].sum() / leaving.sum()), R=float((e[2].sum() / e[1].sum()).sqrt()), blocks=a[0], light=a[1],
                                                  blocks_state=blocks(got_H, exact_H)[0], blocks_traced=b[0], light_traced=b[1])
        del incident, values
        rows.append(row)
        say(f"frame {frame}: new entries {row['entries_new'] / row['entries']:.3f}; exact against path tracing {row['exact']['blocks_traced']:.2f} %; "
            + "; ".join(f"{n}: {v['senders']} senders, {100 * v['entries']:.1f} % of the entries, image {v['blocks']:.3f} % (state {v['blocks_state']:.3f} %), traced {v['blocks_traced']:.2f} %" for n, v in row["limits"].items()))
    np.savez_compressed(sys.argv[1].replace(".json", "_z.npz"), z=np.stack([row.pop("z") for row in rows]))
    med = lambda f: float(np.median([f(row) for row in rows[1:]]))
    summary = {n: {key: med(lambda row: row["limits"][n][key]) for key in rows[0]["limits"][n]} for n in rows[0]["limits"]}
    summary["exact"] = dict(blocks_traced=med(lambda row: row["exact"]["blocks_traced"]), entries_new=med(lambda row: row["entries_new"] / row["entries"]))
    with open(sys.argv[1], "w", encoding="utf8") as f:
        json.dump(dict(settings=P, patches=NP, summary=summary, rows=rows), f, indent=1)
    print(json.dumps(summary, indent=1))
    say(dining.bound())
    dining.end()


if __name__ == "__main__":
    main()
