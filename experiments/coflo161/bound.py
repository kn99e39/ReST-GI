"""bound.py dining|ship out.json [network.pt]: what a selective recomposition of the state could save at most: the frame of a scene in motion, whole and with less and less of the state made anew. Nothing of it is a way to render: the images are wrong on purpose, the times are what is
asked. A measurement on the canonical code (coflo/), which is not changed.

    whole       the frame as it is
    relation    the state is not composed at all (the one of the first frame is read): the edit, the light of the sources, the chains, the relation and the image are made as always. No selective recomposition can be faster: it would have to know, at no cost, that nothing has
                changed
    camera      as relation, and the links between the patches are not brought to the poses either: what is left is what the camera itself asks
    share p     the state is composed, but only this share of the patches (drawn at random) sends and receives light in the two couplings: the same work on fewer patches, without what it would cost to find out which

And how much of the state changes from a frame to the next, by patch (relative L2 of the light that a patch sends): the share of the patches above 1e-3, 1e-2, 1e-1."""
import contextlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
what, out = sys.argv[1], Path(sys.argv[2]); HERE = Path(__file__).resolve().parent
now, wait, med = time.perf_counter, torch.cuda.synchronize, lambda v: 1e3 * float(np.median(v))


def dining_room():
    """The Dining Room by default (experiments/coflo155a/default.py): {edit: function(frame)}, the renderer."""
    sys.path[:0] = [str(HERE.parent / "coflo155a")]
    import default as D, dining
    from frame import to
    from profile_moving import path_of
    room, r = D.made("default"); car, names = room.carrier, dining.moves(); rest = path_of(0, 48)

    def some(k, on):
        p = path_of(k, 48); mine = {n for i in on for n in names[i][0]}
        room.adapter.place(car, {n: m for n, m in dining.placement([p[i] if i in on else rest[i] for i in range(5)]).items() if n in mine}, mitsuba=False)
    return dict(five_groups=lambda k: to(room, k % 48, 48), one_lamp=lambda k: some(k % 48, (3,))), r


def ship():
    """The Spaceship (experiments/coflo158/ship.py), COFLO158_GENERATOR, COFLO158_PATHS and the network as there."""
    sys.path[:0] = [str(HERE.parent / "coflo158")]
    import ship as S
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True)
    r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[3] if len(sys.argv) > 3 else "auto")
    return dict(the_ship=lambda k: s.place(S.path_of(k % 48))), r


edits, r = dict(dining=dining_room, ship=ship)[what](); car, NP = r.carrier, int(r.carrier.NP); first = next(iter(edits.values())); r.update(); whole_way = r._composed
draw = torch.rand(NP, generator=torch.Generator("cuda").manual_seed(1), device="cuda")
for k in range(70): first(k); r.update(view=dict(spp=4, seed=k)); r.image(4, k)


def frames(put, n=36):
    t = []
    for k in range(-6, n):
        put(k + 48), wait(); a = now(); put(k + 49); r.update(view=dict(spp=4, seed=k + 100)); r.image(4, k + 100); wait(); t.append(now() - a)
    return round(med(t[6:]), 2)


@contextlib.contextmanager
def kept(relation=True):
    """The state is not composed: the source state (whose maps the camera reads), the chains and, with ``relation``, the links are brought to the poses."""
    state, c = r.state, r.coupling; held = {n: c.__dict__.get(n) for n in ("update", "settle", "ahead")}

    def not_composed(points, stages):
        if getattr(points, "own", False): points(r.adapter, None, unread=None if r.chains is None else r.chains.patches)
        stages.lap("source")
        if r.chains is not None and r.chains.revision != car.pose_revision: r.chains.trace(received=None)
        stages.lap("chains"); return state
    r._composed = not_composed
    if not relation: c.update, c.settle, c.ahead = (lambda **k: None), (lambda: True), (lambda **k: None)
    try: yield
    finally:
        r._composed = whole_way
        for n, v in held.items(): c.__dict__.pop(n, None) if v is None else c.__dict__.__setitem__(n, v)


@contextlib.contextmanager
def share(p):
    off = draw > p; c = r.coupling; apply = c.apply; masks = {}

    def coupled(q, *a, **kw):
        before, unread = q.unlit, kw.get("unread"); q.unlit = off if before is None else before | off
        kw["unread"] = off if unread is None else masks.setdefault(id(unread), unread | off)
        try: return apply(q, *a, **kw)
        finally: q.unlit = before
    c.apply = coupled
    try: yield
    finally: del c.apply


def light():
    s = r.state; rows = s.flat.reshape(len(s.flat), -1).double(); return rows.clone()


rows = []
for name, put in edits.items():
    for k in range(50): put(k); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
    row = dict(edit=name, patches=NP, whole=frames(put)); d = []
    for k in range(2, 26, 3):
        put(k); r.update(); a = light(); put(k + 1); r.update(); b = light(); x, y = (a - b).norm(dim=1), b.norm(dim=1); lit = y > 1e-4 * y.max(); d.append([float((x[lit] / y[lit] > t).double().mean()) for t in (1e-3, 1e-2, 1e-1)] + [float(x.norm() / y.norm())])
    row["changed_above_0.1_1_10_percent"], row["change_in_all"] = [round(100 * v, 1) for v in np.mean(d, 0)[:3]], round(100 * float(np.mean(d, 0)[3]), 3)
    with kept(): row["relation"] = frames(put)
    with kept(False): row["camera"] = frames(put)
    for p in (.5, .25, .12, .03):
        try:
            with share(p): row[f"share {p}"] = frames(put, 24)
        except Exception as e: row[f"share {p}"] = f"{type(e).__name__}: {e}"[:200]
    row["whole_again"] = frames(put); stages, renewed = {}, []
    for k in range(24):
        put(k); wait(); sec = r.update(); wait(); renewed.append(getattr(r.factors, "renewed", 0))
        for q, v in dict(sec).items(): stages.setdefault(q, []).append(v)
    row["factors_renewed_median_mean"] = [float(np.median(renewed)), round(float(np.mean(renewed)), 1)]
    row["stages"] = {q: round(med(v), 2) for q, v in stages.items()}; rows.append(row); print(json.dumps(row), flush=True)
out.write_text(json.dumps(rows, indent=1)); os._exit(0)
