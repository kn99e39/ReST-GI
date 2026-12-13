"""WL129A invalidation rules and change accounting (numpy).

frozen_rule   WL129 Module G rule exactly (moduleG129.relation_change): sender on a mover, T0 or T1 receiver on a mover, T0 or T1
              segment meeting the mover's T0 or T1 box (padded). It reads the T1 receiver and T1 segment, i.e. the full rebuild at the
              new pose: an evaluation construct, not information an incremental update has before recomputing.
legit_rule    the same geometric dependency model using only information available before recomputation: the stored state of the
              previous pose (receiver, segment, flags) and the mover poses (previous and current boxes, padded):
                sender on a mover | previous receiver on a mover | previous segment meets the previous or current mover box
              | previous record flagged residual-ambiguous (B1-Q flag bit 2)
              In exact arithmetic a T1 receiver on a mover or a T1 segment meeting a box implies the previous segment meets the current
              box (the new first hit lies on the old segment inside the current box) or the previous receiver was on the mover.
changed       receiver patch differs, or the bin differs on a hit record (WL129 definition), against the reference state.
"""
import numpy as np

import cq129a as Q  # noqa: F401
import moduleG129 as G


def changed(ref_hit, ref_bin, hit, bin_):
    r0 = ref_hit.astype(np.int64); r1 = hit.astype(np.int64)
    return (r0 != r1) | ((ref_bin != bin_) & (r0 >= 0))


def _box_mask(seg, boxes):
    m = np.zeros(len(seg), bool)
    o = seg[:, :3].astype(np.float64); e = seg[:, 3:].astype(np.float64)
    for lo, hi in boxes:
        m |= G.seg_box(o, e, lo, hi)
    return m


def mover_masks(tab, K, movers, hit):
    send = np.repeat(np.arange(tab.N), K)
    s_mov = np.isin(tab.POBJ[send], movers)
    r = hit.astype(np.int64)
    r_mov = (r >= 0) & np.isin(tab.POBJ[np.maximum(r, 0)], movers)
    return s_mov, r_mov


def frozen_rule(tab, K, movers, prev, cur, boxes):
    s_mov, r0m = mover_masks(tab, K, movers, prev[0])
    _, r1m = mover_masks(tab, K, movers, cur[0])
    return s_mov | r0m | r1m | _box_mask(prev[2], boxes) | _box_mask(cur[2], boxes)


def legit_rule(tab, K, movers, prev, boxes, prev_flags=None):
    s_mov, r0m = mover_masks(tab, K, movers, prev[0])
    inv = s_mov | r0m | _box_mask(prev[2], boxes)
    parts = {'sender_on_mover': int(s_mov.sum()), 'prev_receiver_on_mover': int(r0m.sum())}
    if prev_flags is not None:
        res = (prev_flags & 4) > 0
        parts['residual_flagged'] = int(res.sum())
        parts['residual_only'] = int((res & ~inv).sum())
        inv |= res
    return inv, parts


def account(ref, cur, inv):
    ch = changed(ref[0], ref[1], cur[0], cur[1])
    n = len(ch)
    return {'records': int(n), 'changed': int(ch.sum()), 'invalidated': int(inv.sum()), 'covered': int((ch & inv).sum()),
            'uncovered': int((ch & ~inv).sum()), 'coverage': float((ch & inv).sum() / ch.sum()) if ch.any() else 1.0,
            'invalidated_frac': float(inv.mean()), 'invalidated_unchanged': int((inv & ~ch).sum()),
            'changed_frac': float(ch.mean())}, ch
