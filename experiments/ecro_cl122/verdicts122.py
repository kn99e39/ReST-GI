"""WL122 frozen Stage A decision rules (pure functions; nothing here reads data).

Estimand eps: pooled debiased relative error over the 32 held-out lights (WL121 metric, eval121.debiased); 95 % cluster-bootstrap CIs
over lights; paired differences d = eps(a) - eps(b) with (dlo, dhi).

Arms (source suffix s: p = ECRO's practical NEE budget, d = dense constructible NEE set, 2^20 rays):
  C<din><dout>_<lev>_<s>  candidate rung: joint spatial-angular Legendre input basis (total degree din over the canonical cell
                          coordinates), output basis of total degree dout in room cells of level lev; T = K G^-1 (oracle projection)
  G_<lv>_<lev>_<s>        cell grid (the constant-basis special case) at input level lv (E / S / F; O: E1 / S1) and room level lev
  R_<lv>_<s>              WL121 relation arm (copied, descriptive)
Persistent bytes: operator entries (int32 row + int32 col + float32 values; a G entry is 12 bytes, a C block 8 + 4 N M bytes).

Matched-budget grid of a rung on an estimand (same source s): among every G arm of that object with persistent bytes <= the rung's
bytes, the one with the smallest eps there (selected per estimand: conservative for C); if no G fits, the smallest G.
WIN: dhi < 0 (C better); LOSS: dlo > 0.
"""
TOL = 0.05                  # adequacy tolerance (WL121)
DIST_MARGIN = 0.02          # non-inferiority margin of the distributed control (WL121)
COEF_CAP = 4 * 2 ** 30      # persistent bytes of one object's single-event operator above which a rung is impractical (one quarter of
                            # the 16 GB device; cannot be the Stage-B rung). Set after the development size probe (sizes, not quality).
GATED_CONC = [('S', 'floor_caustic'), ('LZ', 'focal'), ('LZ', 'read_VTL')]
DESC_CONC = [('S', 'read_V0'), ('LZ', 'annulus')]
DIST = [('O', 'ceiling'), ('O', 'floor_far'), ('O', 'floor_near'), ('O', 'walls')]


def three_state(lo, hi, tol=TOL):
    if hi <= tol:
        return 'ADEQUATE'
    if lo > tol:
        return 'INADEQUATE'
    return 'PRECISION_LIMITED'


def matched_grid(g_rows, c_bytes):
    """g_rows: list of (eps, bytes, arm). The best-eps G with bytes <= c_bytes, else the smallest-bytes G."""
    fit = [r for r in g_rows if r[1] <= c_bytes]
    if fit:
        return min(fit)[2]
    return min(g_rows, key=lambda r: (r[1], r[0]))[2]


def rung_eff(rows):
    """rows: the paired comparisons (dlo, dhi) of one rung on the gated concentrated estimands. Returns WIN count / LOSS count."""
    return sum(r['dhi'] < 0 for r in rows), sum(r['dlo'] > 0 for r in rows)


def h_eff(per_rung):
    """per_rung: {rung: rows on GATED_CONC} for one source regime.
    SUPPORTED     some rung WINs every gated concentrated estimand against its matched-budget grid.
    CONDITIONAL   no rung does, but some rung has >= 2 WIN and no LOSS.
    NOT_SUPPORTED otherwise."""
    best = 'NOT_SUPPORTED'
    for rows in per_rung.values():
        w, l = rung_eff(rows)
        if w == len(rows) and len(rows) > 0:
            return 'SUPPORTED'
        if w >= 2 and l == 0:
            best = 'CONDITIONAL'
    return best


def h_dist(rows):
    """rows: one rung vs its matched-budget grid on the four O estimands (practical source).
    FAIL if any dlo > DIST_MARGIN (a regression beyond the margin is demonstrated); PASS if every dhi < DIST_MARGIN; else INCONCLUSIVE."""
    if any(r['dlo'] > DIST_MARGIN for r in rows):
        return 'FAIL'
    if all(r['dhi'] < DIST_MARGIN for r in rows):
        return 'PASS'
    return 'INCONCLUSIVE'


def h_src(eff_p, eff_d):
    """Does the practical source remove the ideal (dense-source) advantage?
    NO_IDEAL_ADVANTAGE  eff_d NOT_SUPPORTED; REMOVED  eff_d SUPPORTED / CONDITIONAL and eff_p NOT_SUPPORTED; RETAINED otherwise."""
    if eff_d == 'NOT_SUPPORTED':
        return 'NO_IDEAL_ADVANTAGE'
    if eff_p == 'NOT_SUPPORTED':
        return 'REMOVED'
    return 'RETAINED'


def stage_b_gate(per_rung_p, dist_by_rung, bytes_by_rung):
    """Stage B is entered only with a rung that (i) WINs every gated concentrated estimand under the practical source, (ii) has
    H_DIST != FAIL and (iii) persistent bytes <= COEF_CAP on every object. Returns (passed, rung or None, reasons); the qualifying rung
    with the fewest total bytes is the Stage-B rung."""
    ok = []
    reasons = {}
    for rung, rows in per_rung_p.items():
        w, l = rung_eff(rows)
        r = []
        if w < len(rows):
            r.append(f'concentrated WIN {w}/{len(rows)}')
        if dist_by_rung.get(rung) == 'FAIL':
            r.append('distributed FAIL')
        if max(bytes_by_rung[rung].values()) > COEF_CAP:
            r.append('bytes above COEF_CAP')
        reasons[rung] = r
        if not r:
            ok.append((sum(bytes_by_rung[rung].values()), rung))
    if ok:
        return True, min(ok)[1], reasons
    return False, None, reasons


def stage_a(eff_p, eff_d, gate):
    """PROCEED_TO_B if the gate passes; otherwise STOP with the stop condition named (ideal operator shows no advantage /
    practical source removes it / no rung passes the gate)."""
    if gate[0]:
        return 'PROCEED_TO_B'
    if eff_d == 'NOT_SUPPORTED':
        return 'STOP: no ideal (dense-source) advantage over matched-budget grid refinement'
    if eff_p == 'NOT_SUPPORTED':
        return 'STOP: the practical source removes the ideal advantage'
    return 'STOP: no rung passes the Stage B gate (see reasons)'
