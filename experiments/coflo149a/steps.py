"""steps.py scene edits seed out.json: what the steps of a state's composition cost on the device, each by itself (the host waits before and after it), after
random edits of objects; and what they would cost for a part of their patches or link entries. Card alone.

S        the responses of the three states q, G, R: on flat patches, on full patches (surfaces), in media
C        the two couplings: what is done before the entries, the entries, what is done after them; the entries by the kind of their sender and receiver
subset   the surface responses on 10, 25 and 50 % of the full patches
test     the comparison of two incident states patch by patch, on the full patches
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo149"))
from lib149 import *                                            # noqa: E402,F401,F403

from coflo.transport.coupling_kernel import entry_rows          # noqa: E402

scene, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = Room(scene)
sp, st, car = r.split, r.states, r.car
rows = {}


def timed(name, f, *a, **k):
    torch.cuda.synchronize()
    t = time.perf_counter()
    y = f(*a, **k)
    torch.cuda.synchronize()
    rows.setdefault(name, []).append(1e3 * (time.perf_counter() - t))
    return y


def surfaces(x, y, lit=None, fresh=False):
    """The full patches' part of SplitResponse.respond."""
    jobs, clear = st.jobs if lit is None else st._jobs(lit)
    a, b = st.full_values(x, INCIDENT), st.full_values(y, OUTGOING)
    for g, at, places, new in jobs:
        st.operators[g].add(st.whole[g][1][places], a[at], b, at, new and fresh)


def flat(x, y):
    y.flat.copy_(torch.einsum("pcoi,pic->poc", st.matrix, x.flat))


def domains(x, y, seen=False):
    for d in CP._domains(r.medium):
        if d.spec not in r.chain.skip:
            options = getattr(d, "response_options", None)
            d(x.full, y.full, adapter=r.fx, launches=r.settings.launches, packets=r.settings.packets, seed=57, **({} if options is None else options(seen=seen, part=None)))


def coupling(name, x, into, unread, split_entries):
    """SplitCoupling.apply step by step, over what ``into`` holds."""
    C = r.link
    K = next(v for v in vars(C).values() if type(v).__name__ == "SplitCoupling")
    rel, ex = C.rel, C._exposed()
    e, t, (S, A) = entry_rows(rel), K._tables(C.rel, ex, unread), K.nodes_out
    sent, n, m, NB, dev = t["sent"], len(sp.flat_patches), len(sp.full_patches), car.NB, car.device
    new = lambda *size: torch.empty(size, dtype=torch.float32, device=dev)

    def before():
        a, w, b = new(n, S * S + K.wide, 3), None, None
        sent["flat"](x.flat, a)
        if m:
            w = new(m, NB, K.wide, A * A, 3)
            sent["full"](x.full.values, w)
            if sent["bare"] is not None:
                step, many = sent["bare"]
                b = new(many, NB, S * S, A * A, 3)
                step(x.full.values, b)
        return a, w, b

    a, w, b = timed(f"{name}: before the entries", before)
    f0 = torch.zeros((n, t["many"], 3), dtype=torch.float32, device=dev)
    f1 = torch.zeros(t["numbers"], dtype=torch.float32, device=dev) if m else None
    K.data.set(rows=e, inside=int(rel.car is C.car), takes=t["takes"], flat=a, wide=w, values=x.full.values if m else None, bare=b, own=sent["own"], many=t["many"],
               base=t["base"], span=t["span"], onto_flat=f0, onto_full=f1)
    timed(f"{name}: the entries", K.program.apply, len(e), K.data)
    if split_entries:
        full = ~sp.flat
        to, of = full[(e[:, 0] // NB).long()], full[(e[:, 1] // NB).long()]
        for label, on in (("flat to flat", ~of & ~to), ("full to flat", of & ~to), ("flat to full", ~of & to), ("full to full", of & to)):
            part = e[on].contiguous()
            rows.setdefault(f"{name}: share of the entries {label}", []).append(len(part) / len(e))
            if len(part):
                K.data.set(rows=part)
                timed(f"{name}: entries {label}", K.program.apply, len(part), K.data)
            del part
        f0.zero_()
        if m:
            f1.zero_()
        K.data.set(rows=e)
        K.program.apply(len(e), K.data)
    K.data.set(rows=None, flat=None, wide=None, values=None, bare=None, onto_flat=None, onto_full=None)

    def after():
        t["flat"](f0, into.flat, add=False)
        for first, step in t["full"]:
            step(f1[first:], into.full.values, add=False)
        if t["idle"] is not None:
            t["idle"](into.full.values, into.full.values)

    timed(f"{name}: after the entries", after)
    return into


last, s = None, r.source()
r.compose(s, r.learned(r.geometry(), s))                        # makes the coupling's kernel and its tables
done = 0
for label, name, amount, config in drawn(r, count, seed, lights=False):
    r.stand(config)
    s = r.source()
    unread = r.chain.unread
    with r.chain.off(s):
        lit = s.lit().cpu() if s.full is not None else None
        q = SplitField.unset(sp, OUTGOING)
        q.values.zero_()
        timed("q: flat patches", flat, s, q)
        timed("q: full patches", surfaces, s, q, lit, True)
        timed("q: media and glass", domains, s, q)
    I = SplitField.unset(sp, INCIDENT)
    coupling("C q", q, I, None, done >= 2)
    I.values.add_(r.learned(r.geometry(), s).values)
    r.chain.trace(s.received)
    r.chain.add(I)
    timed("G: flat patches", flat, I, q)
    timed("G: full patches", surfaces, I, q)
    timed("G: media and glass", domains, I, q)
    J = SplitField.unset(sp, INCIDENT)
    coupling("C G", q, J, unread, done >= 2)
    through = "read" if r.b._through() and CP._splits(r.medium) else None
    timed("R: read response, surfaces", lambda: CP._respond(J, None, None, None, r.fx, r.settings.launches, r.settings.packets, 57, None, r.read, part=through, skip=r.chain.skip, states=st))
    timed("R: with media", lambda: CP._respond(J, None, None, r.medium, r.fx, r.settings.launches, r.settings.packets, 57, None, r.read, part=through, skip=r.chain.skip, states=st))
    m = len(sp.full_patches)
    if last is not None:
        def differ(a=I, b=last):
            x, y = a.full.values.view(m, -1), b.full.values.view(m, -1)
            return torch.cat([(p - q).abs().sum(1) / p.sum(1).clamp_min(1e-30) for p, q in zip(x.split(32), y.split(32))])
        timed("test: full patches of an incident state", differ)
    for share in (.1, .25, .5):
        some = torch.rand(m, generator=torch.Generator().manual_seed(done)) < share
        timed(f"G on {100 * share:.0f} % of the full patches", surfaces, I, q, some)
    last = SplitField(sp, *INCIDENT, values=I.values.clone())
    done += 1
    if done == count:
        break
result = {k: float(np.median(v[2:] if len(v) > 4 else v)) for k, v in rows.items()}
for k, v in result.items():
    print(f"{scene} {k:44s} {v:8.3f}", flush=True)
finish(out, dict(scene=scene, seed=seed, edits=done, flat=len(sp.flat_patches), full=len(sp.full_patches), ms=result))
