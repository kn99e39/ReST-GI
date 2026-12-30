"""tolerance.py dining|ship out.json [network.pt]: the other side of bound.py: in motion a patch sends anew in the two couplings only when its light has moved by more than t from what it sent last; else it sends that again (so small changes do not add up unnoticed). For t = 0.3, 1
and 3 %: the share of the patches that send anew at a frame, and how far the image is from that of the state composed in full at the same pose, with the same camera rays (64 samples, no Reconstructor), after 16, 32 and 47 frames. Also the share of the links and entries that a frame
makes again whatever the tolerance. The change is read off the full composition: no rule could choose better. Nothing here is faster: the state is composed in full underneath."""
import json, math, os, sys
from pathlib import Path
import numpy as np
import torch
sys.argv, args = [sys.argv[0], sys.argv[1], sys.argv[2], *sys.argv[3:]], sys.argv[1:]; src = (Path(__file__).resolve().parent / "bound.py").read_text(encoding="utf8")
exec(compile(src[:src.index("edits, r = dict(")], "bound.py", "exec"))
edits, r = dict(dining=dining_room, ship=ship)[what](); car = r.carrier; put = next(iter(edits.values())); put(0); r.update()
for k in range(66): put(k % 48); r.update()
apply, split = r.coupling.apply, r.states.split; shown = lambda x: torch.where((x := x.double().clamp(0, 1)) <= .0031308, 12.92 * x, 1.055 * x.clamp_min(.0031308) ** (1 / 2.4) - .055)


def picture(): return sum(r.image(16, 5 + j, reconstructor=None)[0] for j in range(4)) / 4                  # (64 samples in four: the light samples of one image of 64 do not fit the 12 GB of a run in the Spaceship)


def rows_of(f): return [v for v in (f.flat, None if f.full is None else f.full.values.view(len(split.full_patches), -1, 3), *f.held) if v is not None and len(v)]


def with_tolerance(t):
    held, call, sent = {}, [0], []

    def coupled(q, *a, **kw):
        if not hasattr(q, "split"): return apply(q, *a, **kw)
        n = call[0] % 2; call[0] += 1; whole = q.values.clone(); now_ = rows_of(q)
        if n not in held: held[n] = [v.clone() for v in now_]
        moved = many = 0
        for v, old in zip(now_, held[n]):
            size = v.reshape(len(v), -1).norm(dim=1); new = (v - old).reshape(len(v), -1).norm(dim=1) > t * size; old[new] = v[new]; v.copy_(old); moved += int(new.sum()); many += int((size > 0).sum())
        sent.append(moved / max(many, 1))
        try: return apply(q, *a, **kw)
        finally: q.values.copy_(whole)
    return coupled, sent


rows = []
for t in (.003, .01, .03):
    put(47); r.update(); hook, sent = with_tolerance(t); off = {}
    for k in range(48):
        put(k); r.coupling.apply = hook; r.update()
        if k in (16, 32, 47):
            x = shown(picture()); del r.coupling.apply; r.update(); y = shown(picture()); off[k] = dict(psnr=round(-10 * math.log10(max(float((x - y).square().mean()), 1e-20)), 1), mean=float((x - y).abs().mean()), light=round(100 * float(x.mean() / y.mean()), 3))
        r.coupling.__dict__.pop("apply", None)
    rows.append(dict(tolerance=t, first_coupling=round(100 * float(np.mean(sent[4::2])), 1), second_coupling=round(100 * float(np.mean(sent[5::2])), 1), off=off)); print(json.dumps(rows[-1]), flush=True)
put(20); r.update(); rel = r.coupling.rel; told = {k: v for k, v in dict(getattr(rel, "stats", {}) or {}).items() if isinstance(v, (int, float))}; print("relation:", told, flush=True)
out.write_text(json.dumps(dict(rows=rows, relation=told), indent=1)); os._exit(0)
