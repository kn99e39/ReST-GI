"""scout_keep.py out.json [small=0.04] [frames=16] [first=0] [spp=4] [z=0.01,0.03] [scene=0.01] [host=0]: what an image loses when the generator's state is kept
where its input has not moved, alone and together with a last coupling that is brought up to date for the moved senders only (scout_follow.py).

The state E of a patch is a linear function of z = P g, the latent g as the patch receives it, with the patch's own factor a (coflo.transport.kept_factors). Here
E of a patch is kept from the frame in which it was last made while a is the one it was made with and z stays within the limit of the z it was made with
(relative, L2 over the patch's numbers of z); the comparison is with that z, not with the frame before, so what a kept state is off by does not add up. Nothing is
saved here: every frame is composed in full twice (exactly, and with the kept states put in the generator's place), on consecutive frames of the motion
(profile_moving.path_of, all five groups). Told for every frame and limit: the patches whose E is made again, the read state and the image against the exact ones
of the same camera samples (relative L2 of 8 x 8 blocks, light), with the last coupling exact (``E``) and with a last coupling whose senders are carried again when
they have moved by more than ``scene`` times the scene level of their kind (``E+X``)."""

import json
import sys
import time

import dining                                                           # first
import numpy as np
import torch
from coflo.transport.split_states import INCIDENT, OUTGOING, SplitField
from profile_moving import path_of
from coflo.training.global_training import load
from scout_lib import blocks, camera_pass, level, pieces, read, senders, sums, take

GENERATOR = "C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt"
P = dict(dict(small=None, frames=16, first=0, spp=4, z="0.01,0.03", scene=.01, host=0), **{k: v if k == "z" else json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])})
wait, t0 = torch.cuda.synchronize, time.time()


def say(text):
    print(f"[{time.time() - t0:6.1f} s] {text}", flush=True)


class Keeper:
    """The hook of scout_lib.senders: E of the patches that hold (see the module text) is the kept one."""

    def __init__(self, renderer, limit, here):
        self.K, self.limit, self.here, self.E, self.made = renderer.factors, float(limit), here, None, 0

    def __call__(self, E, s):
        K, split = self.K, E.split
        m = s.moments.view(K.P, K.NB, 5, 3).to(torch.float32).permute(0, 3, 1, 2).reshape(K.P, 3, -1, 1)
        z = torch.matmul(K.receive, torch.matmul(K.Q, torch.matmul(K.c, m)).sum(0, keepdim=True)).reshape(K.P, -1)
        if self.E is None:
            self.E, self.z, self.token, self.made = self.here(E.values.clone()), z.clone(), K.token.clone(), K.P
            return
        move = (K.token != self.token).any(1) | (torch.linalg.vector_norm(z - self.z, dim=1) > self.limit * torch.linalg.vector_norm(self.z, dim=1))
        old = SplitField(split, *INCIDENT, values=self.E.to("cuda"))
        take(move, pieces(E), pieces(old))
        E.values.copy_(old.values)
        self.E = self.here(old.values)
        self.z[move], self.token[move], self.made = z[move], K.token[move], int(move.sum())


def main():
    model, meta = load(GENERATOR)
    S = meta["settings"]
    room = dining.Room(512, 512, S["patch_size"], S["budget"], log=say).compile()
    r = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
    car = room.carrier
    NP, split, area = int(car.NP), r.states.split, car.patch_area.double()
    here = (lambda x: x.cpu()) if P["host"] else (lambda x: x)
    keepers = {float(t): Keeper(r, t, here) for t in P["z"].split(",") if t}
    kept, rows, shape = {}, [], lambda x: x.float().cpu().numpy().reshape(512, 512, 3).astype(np.float64)
    for k in range(-2, int(P["frames"])):
        frame = int(P["first"]) + max(k, 0)
        room.place(path_of(frame, 48))
        X, incident, chain, seen = senders(r)
        if k == 0:
            scene = level(NP, area, pieces(X))
        R = read(r, X, incident, chain)
        exact_R = [v.cpu() for _, v in pieces(R)]
        del R, X, incident
        base, records, camera = camera_pass(r, int(P["spp"]), 1000 + frame)
        exact_H = shape(camera.read(records, r.state))
        exact = shape(base) + exact_H
        if k < 0:
            continue
        row = dict(frame=frame, limits={})
        for t, keeper in keepers.items():
            X, incident, chain, _ = senders(r, keeper)
            one = dict(made=keeper.made)
            if k == 0:
                kept[t] = here(X.values.clone())
            values = here(X.values)
            for name in ("E", "E+X"):
                if name == "E":
                    R = read(r, X, incident, chain)
                    del X
                else:
                    new, old = SplitField(split, *OUTGOING, values=values.to("cuda")), SplitField(split, *OUTGOING, values=kept[t].to("cuda"))
                    d = sums(NP, pieces(new), pieces(old))
                    mask = d[2].sqrt() > float(P["scene"]) * scene
                    take(mask, pieces(new), pieces(old))
                    del new
                    R = read(r, old, incident, chain)
                    kept[t], one["senders"] = here(old.values), int(mask.sum())
                    del old
                e = sums(NP, pieces(R), exact_R)
                H = shape(camera.read(records, R))
                del R
                a = blocks(shape(base) + H, exact)
                one[name] = dict(R=float((e[2].sum() / e[1].sum()).sqrt()), blocks=a[0], light=a[1], blocks_state=blocks(H, exact_H)[0])
            del incident, values
            row["limits"][f"{t:g}"] = one
        rows.append(row)
        say(f"frame {frame}: " + "; ".join(f"z {n}: E made again on {v['made']} patches, image {v['E']['blocks']:.3f} % (state {v['E']['blocks_state']:.3f} %), R {v['E']['R']:.1e}; with the last coupling of {v['senders']} senders "
                                           f"{v['E+X']['blocks']:.3f} % (state {v['E+X']['blocks_state']:.3f} %), R {v['E+X']['R']:.1e}" for n, v in row["limits"].items()))
        with open(sys.argv[1], "w", encoding="utf8") as f:
            json.dump(dict(settings=P, patches=NP, rows=rows), f, indent=1)
    say(dining.bound())
    dining.end()


if __name__ == "__main__":
    main()
