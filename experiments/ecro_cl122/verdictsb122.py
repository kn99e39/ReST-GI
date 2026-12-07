"""WL122 Stage B frozen decision rules (pure functions; written and frozen before any Stage B evidence).

Arms per scenario (B1 concentrated -> distributed, B2 distributed -> concentrated HIGH family; stageb122 docstring):
  SEQ_C11_2   sequential application in coefficient space with the Stage B rung (gated)
  DIR_C11_2   direct projection of the composed operator, same bases (no intermediate projection)
  GSEQ_<lv>_<l>  grid composition (d = 0) at object input level lv and room level l (the matched-budget family)
  SEQ_C22_2 / DIR_C22_2 / GDIR_<l>  descriptive
Bytes of an arm: the sum of the persistent bytes of its operators (int32 indices + float32 values).
Matched-budget grid of an arm on an estimand: verdicts122.matched_grid over the GSEQ family with the arm's own bytes.
WIN dhi < 0; LOSS dlo > 0 (paired cluster bootstrap over the held-out lights).
"""
from verdicts122 import matched_grid, three_state, TOL  # noqa: F401  (same matching rule and tolerance as Stage A)

GATED = ('ceiling', 'walls', 'floor_far', 'floor_near')     # both scenarios; floor_caustic descriptive
SCEN = ('B1', 'B2')


def h_comp(rows):
    """rows: one arm vs its matched-budget grid composition on the GATED estimands of one scenario.
    SUPPORTED every estimand WIN; CONDITIONAL no LOSS and >= half WIN; NOT_SUPPORTED otherwise."""
    w = sum(r['dhi'] < 0 for r in rows); l = sum(r['dlo'] > 0 for r in rows)
    if rows and w == len(rows):
        return 'SUPPORTED'
    if l == 0 and 2 * w >= len(rows) and rows:
        return 'CONDITIONAL'
    return 'NOT_SUPPORTED'


def h_inter(h_seq, h_dir):
    """Does the intermediate projection destroy the information? PRESERVED if the sequential coefficient composition keeps an
    advantage (h_seq SUPPORTED / CONDITIONAL); DESTROYED if it does not while the directly projected composed operator does;
    NO_INTRINSIC_ADVANTAGE if neither does."""
    if h_seq != 'NOT_SUPPORTED':
        return 'PRESERVED'
    if h_dir != 'NOT_SUPPORTED':
        return 'DESTROYED'
    return 'NO_INTRINSIC_ADVANTAGE'


def stage_b(h1, h2, i1, i2):
    """COMPOSES if SEQ is SUPPORTED in both scenarios; CONDITIONAL if neither scenario is NOT_SUPPORTED; otherwise STOP with the
    failing scenario(s) and their intermediate-projection label."""
    if h1 == 'SUPPORTED' and h2 == 'SUPPORTED':
        return 'COMPOSES'
    if h1 != 'NOT_SUPPORTED' and h2 != 'NOT_SUPPORTED':
        return 'CONDITIONAL'
    bad = [f'{s}: {i}' for s, h, i in (('B1', h1, i1), ('B2', h2, i2)) if h == 'NOT_SUPPORTED']
    return 'STOP (' + '; '.join(bad) + ')'
