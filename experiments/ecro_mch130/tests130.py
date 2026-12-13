"""WL130 focused tests (state, medium-aware response, coupling, composition, ledgers, linearity, ownership, rigid reuse).

Numerical linearity procedure (declared before primary evidence):
  * mathematical source-linearity: deterministic responses (smooth physical, learned (batch-invariant fixed-shape float32
    blocks), prior) -- homogeneity and superposition of the composed exit state and receiver maps <= 1e-12 relative (float64
    accumulation order only);
  * floating-point evaluation differences: the same learned network evaluated without fixed-shape blocks is reported
    (diagnostic, not gated);
  * stochastic estimator variation: rough responses with a paired random stream are exactly homogeneous; their superposition
    uses different draws and is checked against two-seed Monte Carlo spread (reported);
  * discretised receiver accumulation: index_add order (<= 1e-15 relative), covered by the 1e-12 tolerance.
Run: python tests130.py [out.json]  (uses a freshly trained small network when none is given: interface contract only)
"""
import json, math, sys
import torch

import common130 as CM
import optics128 as O
import scene128 as S
import response130 as RS
import compose130 as K
import couple130 as CP
import learn130 as L

DT, DEV = O.DT, O.DEV
RES = []


def check(name, value, tol, ok=None, **info):
    v = float(value)
    ok = (abs(v) <= tol) if ok is None else bool(ok)
    RES.append({'test': name, 'value': v, 'tol': tol, 'pass': ok, **info})
    print(f"{'PASS' if ok else 'FAIL'} {name}: {v:.3e} (tol {tol:.1e}) {info if info else ''}", flush=True)
    return ok


def gen(s):
    g = torch.Generator(device=DEV); g.manual_seed(s); return g


def run_maps(pl, Kr, atoms, seed, lt):
    maps, omaps, xb = K.new_sink(pl, lt, 1)
    sk = K.Sink(pl, lt, maps[0], omaps[0], xb[0])
    led = K.compose_atoms(pl, Kr, sk, *atoms, gen(seed))
    return maps[0], xb[0], led


def rel(a, b):
    return float((a - b).abs().sum() / b.abs().sum().clamp(min=1e-300))


# ------------------------------------------------------------------------------------------------ response semantics
def t_sides(nets):
    g = gen(1)
    n = 100000
    for name in ('SPH', 'RSPH'):
        dom = O.domain_by_name(name)
        net = nets[dom.alpha > 0]
        n_out = O.normalize(torch.randn((n, 3), generator=g, dtype=DT, device=DEV))
        d = O.normalize(torch.randn((n, 3), generator=g, dtype=DT, device=DEV))
        for inside in (False, True):
            # incident side: exterior incidence travels against the outward normal, interior incidence along it
            d_i = torch.where(((O.dot(d, n_out) < 0) != inside)[:, None], d, -d)
            for Kr in (RS.PhysK(dom), RS.LearnK(dom, net), RS.PriorK(dom)):
                w_r, wt_r, w_t, wt_t, tir = Kr.interact(d_i, n_out, inside, g)
                s = 1 if not inside else -1          # reflected continuation stays on the incident side
                okr = (wt_r == 0) | (s * O.dot(w_r, n_out) >= -1e-12)
                okt = (wt_t == 0) | (s * O.dot(w_t, n_out) <= 1e-12)
                check(f'side_{name}_{Kr.name}_{"int" if inside else "ext"}_R_same_side', float((~okr).double().mean()), 0.0)
                check(f'side_{name}_{Kr.name}_{"int" if inside else "ext"}_T_other_side', float((~okt).double().mean()), 0.0)
                check(f'passive_{name}_{Kr.name}_{"int" if inside else "ext"}', float((wt_r + wt_t - 1).clamp(min=0).max()), 1e-6)
                check(f'nonneg_{name}_{Kr.name}_{"int" if inside else "ext"}', float((-torch.minimum(wt_r, wt_t)).clamp(min=0).max()), 0.0)
                if dom.alpha == 0 and inside:
                    check(f'tir_no_transmission_{name}_{Kr.name}', float(wt_t[tir].abs().max()) if bool(tir.any()) else 0.0, 0.0)


def t_snell_medium():
    """Medium transitions: n1 sin(theta_1) = n2 sin(theta_2) for the prior / physical transmitted direction on both sides, Fresnel at
    normal incidence 0.04, TIR classification at the critical angle (smooth)."""
    dom = O.domain_by_name('SPH')
    n = 20000
    c = torch.linspace(1e-3, 1.0, n, dtype=DT, device=DEV)
    for side in (1, -1):
        d, n_out = L.frame_inputs(c, torch.full_like(c, float(side)))
        inside = side < 0
        nn, ci, w_m, w_s, ct, tir = RS.prior(d, n_out, inside, dom.ior)
        n1, n2 = (dom.ior, 1.0) if inside else (1.0, dom.ior)
        s1 = torch.sqrt(1 - ci ** 2); s2 = torch.sqrt((1 - O.dot(w_s, nn) ** 2).clamp(min=0))
        check(f'snell_{"int" if inside else "ext"}', float((n1 * s1 - n2 * s2)[~tir].abs().max()), 1e-12)
        w_r, w_t, F = O.smooth_interact(d, n_out, inside, dom.ior)
        check(f'prior_matches_physical_T_{"int" if inside else "ext"}', float((w_t - w_s)[~tir].abs().max()), 1e-12)
        check(f'prior_matches_physical_R_{"int" if inside else "ext"}', float((w_r - w_m).abs().max()), 1e-12)
        if inside:
            cc = math.sqrt(1 - 1 / dom.ior ** 2)
            check('tir_classification', float(((ci < cc - 1e-9) != tir).double().mean()), 0.0)
            check('tir_fresnel_one', float((F[tir] - 1).abs().max()), 0.0)


def t_rough_samples():
    """learn130.rough_samples reproduces optics128.rough_interact on the same random stream (training targets = physics)."""
    dom = O.domain_by_name('RSPH')
    n = 50000
    c = torch.rand(n, generator=gen(3), dtype=DT, device=DEV).clamp(min=1e-3)
    for side in (1, -1):
        d, n_out = L.frame_inputs(c, torch.full_like(c, float(side)))
        a = O.rough_interact(d, n_out, side < 0, dom.ior, dom.alpha, gen(4))
        b = L.rough_samples(d, n_out, side < 0, dom.ior, dom.alpha, gen(4))
        check(f'rough_samples_equal_{side}', max(float((x - y).abs().max()) for x, y in zip(a, b[:4])), 0.0)


# ------------------------------------------------------------------------------------------------ coupling / composition
def t_chord_and_beer():
    pl = S.placement('PRISM')
    g = gen(5)
    Pb, f, d_in, flux = S.atoms(pl, S.FIX_LIGHT, 200000, g)
    n0 = pl.dom.normal(Pb, f)
    _, w_t, _ = O.smooth_interact(d_in, n0, False, pl.dom.ior)
    t, f2 = pl.dom.leave(Pb, w_t)
    P2 = Pb + t[:, None] * w_t
    res = torch.stack([(O.vdot(P2, a) - b) if k == 'plane' else (torch.linalg.norm(P2 - a, dim=-1) - b) for k, a, b in pl.dom.cons], 1)
    on = res.gather(1, f2[:, None])[:, 0].abs()
    check('chord_endpoint_on_exit_face', float(on.max()), 1e-12)
    check('chord_endpoint_inside_all', float(res.max().clamp(min=0)), 1e-12)
    check('chord_no_reflection_inside', float(t.min() < 0), 0.0)


def t_composition_equals_oracle(nets):
    """Order-separated composition with the physical K equals the WL128 oracle (same random stream): per-order exit flux, exit
    state and receiver maps, smooth and rough; ledger closure."""
    lt = S.FIX_LIGHT
    for name in ('PRISM', 'SPH', 'RSPH', 'SLAB'):
        pl = S.placement(name)
        atoms = S.atoms(pl, lt, 200000, gen(7))
        mapsK, xbK, led = run_maps(pl, RS.PhysK(pl.dom), atoms, 11, lt)
        maps0, omaps0, xb0 = K.new_sink(pl, lt, 1)
        sk = K.Sink(pl, lt, maps0[0], omaps0[0], xb0[0])
        Pb, f, d_in, flux = atoms
        ex = torch.zeros((K.ORD_MAX + 1, 3), dtype=DT, device=DEV)

        def cb(b, o, w, tau, face, plen, ntir):
            sk.put(S.branch_family(b), K.ord_group(None if b == 0 else b - 1), o, w, flux * tau,
                   (ntir >= 1) if (b > 0 and pl.dom.alpha == 0) else None, face=face)
            ex[b] += (flux * tau).sum(0)
        O.exits(pl.dom, Pb, f, d_in, gen=gen(11), kmax=K.ORD_MAX, cb=cb)
        check(f'compose_eq_oracle_maps_{name}', rel(mapsK, maps0[0]), 1e-12)
        check(f'compose_eq_oracle_exitstate_{name}', rel(xbK, xb0[0]), 1e-12)
        check(f'compose_eq_oracle_order_flux_{name}', float((led.exit - ex).abs().sum() / ex.abs().sum()), 1e-12)
        check(f'ledger_closure_phys_{name}', led.report()['closure_rel'], 1e-12)
        Lr, _, ledl = run_maps(pl, RS.LearnK(pl.dom, nets[pl.dom.alpha > 0]), atoms, 11, lt)
        check(f'ledger_closure_learn_{name}', ledl.report()['closure_rel'], 1e-12)


def t_linearity(nets):
    lt = S.FIX_LIGHT
    for name in ('PRISM', 'SPH', 'RSPH'):
        pl = S.placement(name)
        Pb, f, d_in, flux = S.atoms(pl, lt, 120000, gen(21))
        n2 = Pb.shape[0] // 2
        for Kr in (RS.PhysK(pl.dom), RS.LearnK(pl.dom, nets[pl.dom.alpha > 0]), RS.PriorK(pl.dom)):
            base, xb, _ = run_maps(pl, Kr, (Pb, f, d_in, flux), 31, lt)
            h, xh, _ = run_maps(pl, Kr, (Pb, f, d_in, 2 * flux), 31, lt)
            z, _, _ = run_maps(pl, Kr, (Pb, f, d_in, 0 * flux), 31, lt)
            check(f'homogeneity_{name}_{Kr.name}', rel(h, 2 * base), 1e-12)
            check(f'zero_input_{name}_{Kr.name}', float(z.abs().sum()), 0.0)
            a1, x1, _ = run_maps(pl, Kr, (Pb[:n2], f[:n2], d_in[:n2], flux[:n2]), 31, lt)
            a2, x2, _ = run_maps(pl, Kr, (Pb[n2:], f[n2:], d_in[n2:], flux[n2:]), 31, lt)
            if pl.dom.alpha == 0:
                check(f'superposition_{name}_{Kr.name}', rel(a1 + a2, base), 1e-12)
            else:
                # stochastic: different draws; the exit-state difference is compared with a second independent realisation
                b2, xb2, _ = run_maps(pl, Kr, (Pb, f, d_in, flux), 32, lt)
                check(f'superposition_stochastic_{name}_{Kr.name}', rel(x1 + x2, xb), 3 * rel(xb2, xb) + 1e-3,
                      mc_spread=rel(xb2, xb))
        # floating-point diagnostic: unblocked evaluation of the learned network (batch-shape dependent kernels)
        if pl.dom.alpha == 0:
            net = nets[False]
            Kr = RS.LearnK(pl.dom, net)
            nn_, ci, _, _, ct, tir = RS.prior(d_in, pl.dom.normal(Pb, f), False, pl.dom.ior)
            X = RS.features(ci, torch.ones_like(ci), ct, tir)
            with torch.no_grad():
                full = net(X); halves = torch.cat([net(X[:n2]), net(X[n2:])])
            RES.append({'test': f'diag_unblocked_batch_shape_{name}', 'value': float((full - halves).abs().max()), 'tol': None, 'pass': True})


def t_bounce_ownership():
    """BOUNCE family: atoms only from room faces (emitter-blocked directions carry nothing); a room point in the domain's shadow
    receives no direct light (glass as occluder); the room state is non-negative."""
    pl = S.placement('SPH'); lt = S.FIX_LIGHT
    g = gen(41)
    c = pl.rigid.to_world_p(torch.zeros((1, 3), dtype=DT, device=DEV))[0]
    lc = O.t3(lt['pos'])
    dirn = O.normalize((c - lc)[None])[0]
    tfl = float(-lc[1] / dirn[1])
    x = (lc + tfl * dirn)[None].expand(4096, 3).contiguous()
    E = CP.light_irradiance(pl, lt, x, CP.FACE_N[0].expand_as(x), g)
    check('bounce_shadow_no_direct_light', float(E.abs().max()), 0.0)
    room = CP.RoomState(pl, lt, 4, g)
    check('room_state_nonneg', float((-room.L).clamp(min=0).max()), 0.0)
    Pb, f, d_in, flux = CP.bounce_atoms(pl, lt, 100000, g, room)
    yw = pl.rigid.to_world_p(Pb); ww = pl.rigid.to_world_d(-d_in)
    face, _, _, _ = S.G.room_hit(yw, ww, lc)
    check('bounce_atoms_from_room_only', float((face < 0).double().mean()), 0.0)
    check('bounce_atoms_outgoing_from_domain', float((O.dot(-d_in, pl.dom.normal(Pb, f)) <= 0).double().mean()), 0.0)


def t_rigid_reuse(nets):
    """Object-local internal relation and learned response are placement independent: the same object-local incident atoms give
    an identical exit state (domain-local) under a different rigid placement; only the external flight changes."""
    lt = S.FIX_LIGHT
    for name in ('PRISM', 'SPH'):
        p0 = S.placement(name); p1 = S.placement(name, 'moved')
        atoms = S.atoms(p0, lt, 100000, gen(51))
        Kr = RS.LearnK(p0.dom, nets[False])
        m0, x0, _ = run_maps(p0, Kr, atoms, 61, lt)
        m1, x1, _ = run_maps(p1, RS.LearnK(p1.dom, nets[False]), atoms, 61, lt)
        check(f'rigid_exit_state_identical_{name}', rel(x1, x0), 1e-12)
        check(f'rigid_domain_identity_{name}', float(p0.ident()['domain_hash'] != p1.ident()['domain_hash']), 0.0)


def t_tir_beams():
    pl = S.placement('PRISM')
    beams, info = CP.tir_beams(pl)
    for b, i in zip(beams, info):
        check(f'tir_beam_angle_{i["offset_deg"]:+.1f}', i['theta_actual_deg'] - i['theta_target_deg'], 1e-6, face=i['first_interior_face'])


def run_all(nets):
    RES.clear()
    import tests128 as T8
    T8.RES.clear()
    for t in (T8.t_fresnel, T8.t_closure, T8.t_ggx, T8.t_ports, T8.t_lattice, T8.t_rigid):
        t()
    RES.extend({**r, 'test': 'wl128:' + r['test']} for r in T8.RES)
    for t in (lambda: t_sides(nets), t_snell_medium, t_rough_samples, t_chord_and_beer, lambda: t_composition_equals_oracle(nets),
              lambda: t_linearity(nets), t_bounce_ownership, lambda: t_rigid_reuse(nets), t_tir_beams):
        t()
    return {'n': len(RES), 'n_pass': sum(r['pass'] for r in RES), 'tests': list(RES)}


if __name__ == '__main__':
    nets = {}
    for rough in (False, True):
        nets[rough], _ = L.train(rough, 4242 + rough, 1 << 16, 1 << 13, 1500, M=32)
    r = run_all(nets)
    print(r['n_pass'], '/', r['n'])
    if len(sys.argv) > 1:
        CM.jd(r, sys.argv[1])
