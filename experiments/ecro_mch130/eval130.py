"""WL130 Stage B / C / E evaluation harness: every arm on one (placement, source) configuration, two independent halves.

Sources: 'light' (sphere emitter atoms, scene128.atoms), 'beam' (collimated beam, scene128.beam_atoms), 'bounce' (emitter -> room
Lambert -> domain, couple130), 'mix' (light + bounce in the same evaluation).
Arms:
  B0    WL128 oracle (optics128.exits) on exact atoms (bounce: exact per-hit E_dir)
  B1    native ECRO unsupported-path baseline: the native estimand carries no light-side optical family (zero optical maps)
  B2    WL128 explicit two-sided composition B2f (arms128.arm_b2, interior (5, 11) lattice), unchanged
  B3    existing H2 state through the WL130 composition: SRC (7, 3) source moments, local441 (3, 7) interior / exterior outgoing
        moments, physical K, internal chord coupling
  B4    selected medium-aware state, physical K (= C0): dielectric (singular-response) ports carry the concentrated atom state
        for every incident field (emitter light, gathered opaque room light, every dielectric output); opaque ports carry H2
        moments (the room's opaque outgoing state, couple130.RoomState), converted to dielectric incident atoms by the gather
        coupling
  B4d   refined distributed-only control: SRCF (7, 7) source, OUTF (5, 11) outgoing moments, physical K
  B4m   moment-projected control of B4: the gathered opaque (distributed) incident field projected onto SRC (7, 3) exterior
        incident moments at the dielectric and consumed by quadrature decoding (emitter atoms as in B4)
  C1    WL128 scalar compiled table (stored, hash-checked), scalar source state
  C2_s  learned medium-aware H2 boundary response (seed s) on the B4 state contract
  C3_s  WL128 object-level learned compiled response (stored checkpoints)
  C4    structural-prior control (PriorK) on the B4 state contract
B4 replays B0's random stream (paired): for exact atoms the two are the same computation in a different code path.
"""
import time
import torch

import optics128 as O
import ports128 as P
import scene128 as S
import arms128 as A
import evalbc128 as E
import response130 as RS
import compose130 as K
import couple130 as CP

DT, DEV = O.DT, O.DEV
STREAM = {'B0': 0, 'B4': 0, 'B1': 1, 'B2': 2, 'B3': 3, 'B4d': 4, 'B4m': 5, 'C1': 6, 'C4': 7, 'C2': 8, 'C3': 9}


def base_of(a):
    return a.split('_')[0]


def stream_seed(seed, h, a):
    b = base_of(a)
    extra = int(a.split('_s')[1]) % 1000 if '_s' in a else 0
    return int(seed) * 2 + h + 7_000_001 + 100_003 * STREAM[b] + 17 * extra


def _atoms(pl, src, obj, lt, nb, g, g0, room):
    """Returns (exact atoms for B0, state atoms for the other arms, distributed-flag for the state atoms)."""
    if src == 'light':
        a = S.atoms(pl, obj, nb, g)
        return a, a, torch.zeros(a[0].shape[0], dtype=torch.bool, device=DEV)
    if src == 'beam':
        a = S.beam_atoms(pl, obj, nb, g)
        return a, a, torch.zeros(a[0].shape[0], dtype=torch.bool, device=DEV)
    if src == 'bounce':
        ex = CP.bounce_atoms(pl, lt, nb, g0, None)
        st = CP.bounce_atoms(pl, lt, nb, g, room)
        return ex, st, torch.ones(st[0].shape[0], dtype=torch.bool, device=DEV)
    if src == 'mix':
        la = S.atoms(pl, lt, nb, g)
        ex = CP.bounce_atoms(pl, lt, nb, g0, None)
        st = CP.bounce_atoms(pl, lt, nb, g, room)
        cat = lambda x, y: tuple(torch.cat([u, v]) for u, v in zip(x, y))
        dist = torch.cat([torch.zeros(la[0].shape[0], dtype=torch.bool, device=DEV), torch.ones(st[0].shape[0], dtype=torch.bool, device=DEV)])
        return cat(la, ex), cat(la, st), dist
    raise KeyError(src)


def run_config(pl, src, obj, n_half, seed, arms, ctx, batch=1 << 18):
    """ctx: {'lt': light (receivers' emitter / bounce source), 'room': RoomState or None, 'nets': {seed: Net}, 'c3': {seed: Learned},
    'c1': ScalarTable}. Returns (res {arm: dict(maps, omaps, xb)}, info {arm: {seconds, ledger}})."""
    lt = ctx['lt']
    room = ctx.get('room')
    lat = {k: P.Lattice(*v) for k, v in (('SRC', A.SRC), ('SRCF', A.SRCF), ('OUT', A.OUT), ('OUTF', A.OUTF))}
    res, info = {}, {}
    for a in arms:
        maps, omaps, xb = K.new_sink(pl, lt)
        res[a] = {'maps': maps, 'omaps': omaps, 'xb': xb}
        info[a] = {'seconds': 0.0, 'ledger': K.Ledger(), 'n_atoms': 0}
    Ks = {}
    for a in arms:
        b = base_of(a)
        if b in ('B4', 'B4m', 'B3', 'B4d'):
            Ks[a] = RS.PhysK(pl.dom)
        elif b == 'C4':
            Ks[a] = RS.PriorK(pl.dom)
        elif b == 'C2':
            Ks[a] = RS.LearnK(pl.dom, ctx['nets'][int(a.split('_s')[1])])
    state_dist = [a for a in arms if base_of(a) == 'B4m']                     # control: distributed part as SRC moments
    for h in range(2):
        g = torch.Generator(device=DEV); g.manual_seed(int(seed) * 2 + h)
        g0 = torch.Generator(device=DEV); g0.manual_seed(int(seed) * 2 + h + 3_000_001)
        gens = {}
        for a in arms:
            gens[a] = torch.Generator(device=DEV); gens[a].manual_seed(stream_seed(seed, h, a))
        sinks = {a: K.Sink(pl, lt, res[a]['maps'][h], res[a]['omaps'][h], res[a]['xb'][h]) for a in arms}
        wsinks = {a: A.Sink(pl, lt, res[a]['maps'][h]) for a in arms if base_of(a) in ('B2', 'C1', 'C3')}
        alpha = {k: torch.zeros((pl.ports.NP * P.NB * lat[k].per, 3), dtype=DT, device=DEV) for k in ('SRC', 'SRCF')}
        alpha_d = torch.zeros_like(alpha['SRC'])
        sstate = torch.zeros((pl.ports.NP * P.NB, 3), dtype=DT, device=DEV)
        conc_mass = torch.zeros(3, dtype=DT, device=DEV)
        done = 0
        need_d = any(base_of(a) == 'B4m' for a in arms)
        while done < n_half:
            nb = min(batch, n_half - done)
            ex, st, dist = _atoms(pl, src, obj, lt, nb, g, g0, room)
            sc = nb / n_half
            ex = ex[:3] + (ex[3] * sc,); st = st[:3] + (st[3] * sc,)
            Pb, f, d_in, flux = st
            if need_d and dist.any():
                alpha_d += A.encode_source(pl, lat['SRC'], Pb[dist], f[dist], d_in[dist], flux[dist])
            conc_mass += flux[~dist].sum(0)
            if any(base_of(a) in ('B3', 'B4d') for a in arms):
                alpha['SRC'] += A.encode_source(pl, lat['SRC'], Pb, f, d_in, flux)
                alpha['SRCF'] += A.encode_source(pl, lat['SRCF'], Pb, f, d_in, flux)
            if any(base_of(a) == 'C1' for a in arms):
                sstate += A.scalar_source(pl, Pb, f, d_in, flux)
            for a in arms:
                t0 = time.time()
                b = base_of(a)
                if b == 'B0':
                    P0, f0, d0, fl0 = ex
                    led = K.Ledger(); led.input = fl0.sum(0)

                    def cb(br, o, w, tau, face, plen, ntir, sk=sinks[a], fl=fl0, led=led):
                        e_ = fl * tau
                        sk.put(S.branch_family(br), K.ord_group(None if br == 0 else br - 1), o, w, e_,
                               (ntir >= 1) if (br > 0 and pl.dom.alpha == 0) else None, face=face)
                        led.exit[br] += e_.sum(0)
                    exr = O.exits(pl.dom, P0, f0, d0, gen=gens[a], kmax=K.ORD_MAX, cb=cb)
                    led.absorbed = (fl0 * exr.absorbed).sum(0); led.masked = (fl0 * exr.masked).sum(0)
                    led.lost = (fl0 * exr.lost).sum(0); led.trapped = (fl0 * exr.trapped).sum(0); led.orders = exr.nb - 1
                    info[a]['ledger'].add(led); info[a]['n_atoms'] += int(P0.shape[0])
                elif b == 'B4m':
                    m = ~dist
                    if m.any():
                        led = K.compose_atoms(pl, Ks[a], sinks[a], Pb[m], f[m], d_in[m], flux[m], gens[a])
                        info[a]['ledger'].add(led); info[a]['n_atoms'] += int(m.sum())
                elif b in ('B4', 'C2', 'C4'):
                    led = K.compose_atoms(pl, Ks[a], sinks[a], Pb, f, d_in, flux, gens[a])
                    info[a]['ledger'].add(led); info[a]['n_atoms'] += int(Pb.shape[0])
                elif b == 'B2':
                    led = A.arm_b2(pl, wsinks[a], P.Lattice(*A.OUTF), Pb, f, d_in, flux, gens[a], n_per_unit=nb)
                    L_ = K.Ledger(); L_.input = led['input']; L_.exit[0] = led['exit']; L_.absorbed = led['absorbed']
                    L_.masked = led['masked']; L_.lost = led['lost']; L_.trapped = led['truncated']; L_.orders = led['orders']
                    info[a]['ledger'].add(L_)
                elif b == 'C3':
                    ctx['c3'][int(a.split('_s')[1])].eval(wsinks[a], Pb, f, d_in, flux, gens[a])
                torch.cuda.synchronize(); info[a]['seconds'] += time.time() - t0
            done += nb
        # ---------------------------------------------------------------- moment-state consumption after accumulation
        tot_in = float(conc_mass.sum() + alpha_d.sum())
        for a in arms:
            t0 = time.time()
            b = base_of(a)
            if b == 'B3':
                info[a]['ledger'].add(K.compose_moments(pl, Ks[a], sinks[a], lat['SRC'], lat['OUT'], lat['OUT'], alpha['SRC'], n_half, gens[a]))
            elif b == 'B4d':
                info[a]['ledger'].add(K.compose_moments(pl, Ks[a], sinks[a], lat['SRCF'], lat['OUTF'], lat['OUTF'], alpha['SRCF'], n_half, gens[a]))
            elif a in state_dist and float(alpha_d.sum()) > 0:
                nd = max(1024, int(round(n_half * float(alpha_d.sum()) / max(tot_in, 1e-300))))
                for Pq, fq, wq, flq in K._decode_batches(pl.ports, lat['SRC'], alpha_d, nd, gens[a], +1):
                    led = K.compose_atoms(pl, Ks[a], sinks[a], Pq, fq, -wq, flq, gens[a])
                    info[a]['ledger'].add(led); info[a]['n_atoms'] += int(Pq.shape[0])
            elif b == 'C1':
                bb = ctx['c1'].apply(sstate)
                ctx['c1'].fly(wsinks[a], bb, n_half, gens[a])
            torch.cuda.synchronize(); info[a]['seconds'] += time.time() - t0
    out = {}
    for a in arms:
        out[a] = {k: v.float().cpu() for k, v in res[a].items()}
        info[a]['ledger'] = info[a]['ledger'].report() if base_of(a) not in ('B1', 'C1', 'C3') else None
    return out, info


# ------------------------------------------------------------------------------------------------ metrics
def _bias(d0, d1, ref):
    L1 = float(((d0 + d1) / 2).abs().sum()) / max(float(ref.abs().sum()), 1e-300)
    nz = float((d0 - d1).abs().sum()) / 2 / max(float(ref.abs().sum()), 1e-300)
    return {'L1': L1, 'noise': nz, 'bias': max(L1 * L1 - nz * nz, 0.0) ** 0.5}


def order_metrics(ra, rr, ports):
    """Per order group: receiver flux ratio and noise-corrected L1 at 3.125 cm (order maps), and exit-boundary errors of the
    exterior exit state: identity (face), spatial (patch), angular (bin within face) and joint (patch, bin) L1."""
    oa, orf = ra['omaps'].double(), rr['omaps'].double()
    xa, xr = ra['xb'].double(), rr['xb'].double()
    tot = float(orf.mean(0).sum())
    fpid = ports.face_of_patch(torch.arange(ports.NP)).cpu()
    out = []
    for gi in range(K.NORD):
        r = orf[:, gi].mean(0); share = float(r.sum()) / max(tot, 1e-300)
        row = {'group': gi, 'share': share}
        if share < 1e-4:
            out.append(row); continue
        row['flux_rel'] = float(oa[:, gi].mean(0).sum()) / float(r.sum()) - 1
        row['flux_noise'] = abs(float((oa[0, gi] - orf[0, gi]).sum()) - float((oa[1, gi] - orf[1, gi]).sum())) / 2 / float(r.sum())
        row.update({f'recv3_{k}': v for k, v in _bias(oa[0, gi] - orf[0, gi], oa[1, gi] - orf[1, gi], r).items()})
        xA = xa[:, gi].reshape(2, ports.NP, P.NB, 3).sum(-1); xR = xr[:, gi].reshape(2, ports.NP, P.NB, 3).sum(-1)
        ref = xR.mean(0)
        row['exit_joint'] = _bias(xA[0] - xR[0], xA[1] - xR[1], ref)['bias']
        row['exit_patch'] = _bias((xA[0] - xR[0]).sum(-1), (xA[1] - xR[1]).sum(-1), ref.sum(-1))['bias']
        fa = torch.zeros((2, len(ports.faces), P.NB), dtype=DT); fr = torch.zeros_like(fa)
        fa.index_add_(1, fpid, xA); fr.index_add_(1, fpid, xR)
        row['exit_face'] = _bias((fa[0] - fr[0]).sum(-1), (fa[1] - fr[1]).sum(-1), fr.mean(0).sum(-1))['bias']
        row['exit_angular'] = _bias(fa[0] - fr[0], fa[1] - fr[1], fr.mean(0))['bias']
        out.append(row)
    return out


def arm_metrics(res, ref='B0', ports=None):
    out = {}
    for a, r in res.items():
        if a == ref:
            continue
        m = E.metrics(r['maps'], res[ref]['maps'])
        if ports is not None and float(r['omaps'].abs().sum()) > 0:
            m['orders'] = order_metrics(r, res[ref], ports)
        out[a] = m
    return out
