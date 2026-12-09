"""WL121 frozen decision rules (pure functions; inputs are the analysis table rows). Nothing here reads data.

Row of an estimand k and arm a: eps (pooled debiased relative error over the held-out lights), lo / hi (cluster-bootstrap 95 % CI over
lights), and for paired differences d = eps(a) - eps(b): dlo / dhi.

Estimand sets (protocol):
  concentrated  S floor_caustic, LZ focal, LZ annulus, S read_V0 (through-sphere reads), LZ read_VTL (through-lens reads)
  control       O floor_near, O floor_far, O walls, O ceiling
Arms (practical source = ECRO's NEE count): C* = C_<primary level>_p; the G family = every G_<input level>_<room level>_p and Gfit_p;
the best G of an estimand = the G with the smallest eps there (selected per estimand: conservative for C).
"""
TOL = 0.05              # adequacy tolerance (WL119B / WL120 tol; declared for this estimand)
DIST_MARGIN = 0.02      # non-inferiority margin of the distributed control
MIN_WINS = 3            # of the 5 concentrated estimands for CONDITIONAL


def three_state(lo, hi, tol=TOL):
    if hi <= tol:
        return 'ADEQUATE'
    if lo > tol:
        return 'INADEQUATE'
    return 'PRECISION_LIMITED'


def h_conc(rows):
    """rows: per concentrated estimand dict(dlo, dhi, c_bytes, g_bytes) for C* - best G.
    SUPPORTED     every estimand WIN (dhi < 0) and bytes(C*) <= bytes(best G) on every estimand.
    CONDITIONAL   no LOSS (dlo > 0) and either every estimand WIN with the storage condition failing somewhere, or >= MIN_WINS WIN.
    NOT_SUPPORTED otherwise (any LOSS, or fewer than MIN_WINS wins)."""
    win = [r['dhi'] < 0 for r in rows]; loss = [r['dlo'] > 0 for r in rows]
    store = [r['c_bytes'] <= r['g_bytes'] for r in rows]
    if any(loss):
        return 'NOT_SUPPORTED'
    if all(win) and all(store):
        return 'SUPPORTED'
    if all(win) or sum(win) >= MIN_WINS:
        return 'CONDITIONAL'
    return 'NOT_SUPPORTED'


def h_dist(rows):
    """rows: per control estimand dict(dlo, dhi, c_state) for C*_O - best G_O.
    SUPPORTED iff every estimand has dhi <= DIST_MARGIN or C* ADEQUATE; NOT_SUPPORTED iff some estimand has dlo > DIST_MARGIN and C*
    is not ADEQUATE there; else INCONCLUSIVE."""
    ok = [r['dhi'] <= DIST_MARGIN or r['c_state'] == 'ADEQUATE' for r in rows]
    bad = [r['dlo'] > DIST_MARGIN and r['c_state'] != 'ADEQUATE' for r in rows]
    if all(ok):
        return 'SUPPORTED'
    if any(bad):
        return 'NOT_SUPPORTED'
    return 'INCONCLUSIVE'


def h_src(conc_practical, conc_dense):
    """Constructible source information (brief Q4). Both source regimes are constructible NEE ray sets of the light at the object's
    surface (no field after the object, no external higher-order tracing): 'p' = ECRO's own budget (16 points / patch x 64 emitter
    samples; identical acquisition for G and C), 'd' = a dense set of 2^20 rays (acquisition cost reported).
    SUPPORTED     H_CONC (practical) is SUPPORTED or CONDITIONAL (advantage at ECRO's acquisition budget).
    CONDITIONAL   not at ECRO's budget, but H_CONC (dense) is SUPPORTED or CONDITIONAL (advantage needs more NEE rays).
    NOT_SUPPORTED neither."""
    ok = ('SUPPORTED', 'CONDITIONAL')
    if conc_practical in ok:
        return 'SUPPORTED'
    if conc_dense in ok:
        return 'CONDITIONAL'
    return 'NOT_SUPPORTED'


def h_reloc(conc_practical, c_state_bytes, g_state_bytes):
    """Bottleneck relocation (brief Q5). By construction C reads no room grid, uses no oracle incident field when practical, and traces
    nothing external at application. AVOIDED iff H_CONC (practical) is SUPPORTED / CONDITIONAL and on every concentrated estimand the
    per-source state of C* (its ray list) is <= the per-source state of the best G (binned s + its room table); PARTIAL iff the
    advantage holds but C*'s per-source state is larger somewhere; NOT_APPLICABLE iff there is no practical advantage."""
    if conc_practical not in ('SUPPORTED', 'CONDITIONAL'):
        return 'NOT_APPLICABLE'
    if all(c <= g for c, g in zip(c_state_bytes, g_state_bytes)):
        return 'AVOIDED'
    return 'PARTIAL'


def material(rows_same_level):
    """Brief Q1 (descriptive companion to the formulation): at the SAME input cells, C (relations + unbinned rays) vs G (cell table at
    its best room level) and vs C_bin (the same relations fed the binned source). MATERIAL iff, on every concentrated estimand, both
    C - G and C - C_bin have dhi < 0 at the primary level."""
    return 'MATERIAL' if all(r['dhi_g'] < 0 and r['dhi_bin'] < 0 for r in rows_same_level) else 'NOT_SHOWN'


def architecture(tests_ok, conc, dist, src, reloc):
    """Completion question (brief Q6).
    STOPPED_INCONSISTENT  a contract test failed.
    JUSTIFIED             conc SUPPORTED / CONDITIONAL, dist not NOT_SUPPORTED, src SUPPORTED, reloc AVOIDED or PARTIAL.
    NOT_JUSTIFIED         conc NOT_SUPPORTED and src NOT_SUPPORTED (no advantage with either constructible source).
    CONDITIONAL           otherwise (e.g. an advantage only with the dense source, or without distributed support)."""
    if not tests_ok:
        return 'STOPPED_INCONSISTENT'
    if src == 'NOT_SUPPORTED':
        return 'NOT_JUSTIFIED'
    if src == 'SUPPORTED' and dist != 'NOT_SUPPORTED' and reloc in ('AVOIDED', 'PARTIAL'):
        return 'JUSTIFIED'
    return 'CONDITIONAL'
