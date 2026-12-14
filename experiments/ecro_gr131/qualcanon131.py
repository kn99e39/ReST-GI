"""WL131 Amendment 1 item 2 qualification: the canonical persistent trace representation of lifecycle131 (read-only checks).

On one case at T0 (fresh state of lifecycle131.Life, seed S) and on a raw re-trace of the same rays:
  P1  hbin == MISS_HBIN exactly where hit < 0; hbin < NB where hit >= 0
  P2  on hits, persistent hbin == raw hbin == the raw B1-Q bin (no change of any defined value)
  P3  persistent flags == raw flags with bit 1 cleared; bits 0 / 2 / 3 (coincident, residual, tie) identical to raw
  P4  diag_bit1 == raw bit 1; raw_hbin == raw B1-Q bin on every ray
  P5  hit, t, segment identical to the raw B1-Q trace
  P6  compare() sensitivity: a one-ray change of any persistent field (hit, hbin on a hit, t, flags bit 0 / 2 / 3, seg) makes
      'exact' false; a change of raw_hbin or diag_bit1 leaves 'exact' true and is counted in raw_diagnostic
python qualcanon131.py OUT.json CASE --seed S"""
import envb1_131 as EB  # noqa: F401  (must be first)
import argparse
import json
import os

import numpy as np

import gr131 as G
import lifecycle131 as LC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("case")
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    L = LC.Life(a.case, 1024, a.seed, 512, 64)
    F = L.fresh()
    res = dict(case=a.case, seed=a.seed, addressing=os.environ.get("GR131_ADDRESSING", "QP"), parts={})
    ok_all = True
    for part in ("r3", "p1", "p2"):
        S = F[part]
        raw = L.cs.trace({k: S[k] for k in ("pid", "b", "u0", "u1", "u2", "u3")}, seg=True)
        hit = S["hit"]; miss = hit < 0
        rfl = raw["flags"].astype(np.int64); fl = S["flags"].astype(np.int64)
        chk = dict(
            rays=int(len(hit)), miss_rays=int(miss.sum()),
            P1_sentinel_iff_miss=bool(np.array_equal(S["hbin"] == LC.MISS_HBIN, miss)),
            P1_hit_bins_in_range=bool((S["hbin"][~miss] < G.NB).all()),
            P2_hit_hbin_equal_raw=bool(np.array_equal(S["hbin"][~miss], raw["hbin"][~miss])
                                       and np.array_equal(S["raw_hbin"][~miss], raw["hbin"][~miss])),
            P3_flags_equal_raw_without_bit1=bool(np.array_equal(fl, rfl & ~2)),
            P3_bits_0_2_3_equal=bool(np.array_equal(fl & LC.STATE_FLAG_MASK, rfl & LC.STATE_FLAG_MASK)),
            P3_no_bit1_in_state=bool(((fl & 2) == 0).all()),
            P4_diag_bit1_equal_raw=bool(np.array_equal(S["diag_bit1"].astype(np.int64), (rfl >> 1) & 1)),
            P4_raw_hbin_equal_raw=bool(np.array_equal(S["raw_hbin"], raw["hbin"])),
            P5_hit_t_seg_equal=bool(np.array_equal(hit, raw["hit"]) and np.array_equal(S["t"].view(np.uint32), raw["t"].view(np.uint32))
                                    and np.array_equal(S["seg"].view(np.uint32), raw["seg"].view(np.uint32))),
            raw_bits=dict(bit0=int(((rfl >> 0) & 1).sum()), bit1=int(((rfl >> 1) & 1).sum()), bit2=int(((rfl >> 2) & 1).sum()),
                          bit3=int(((rfl >> 3) & 1).sum())),
            raw_miss_hbin_distinct=int(len(np.unique(raw["hbin"][miss]))) if miss.any() else 0)
        ok_all &= all(v for k, v in chk.items() if k.startswith("P"))
        res["parts"][part] = chk
    # P6 compare() sensitivity on synthetic one-ray changes of a copy of the fresh state
    sens = {}
    S0 = F["r3"]
    ih = int(np.flatnonzero(S0["hit"] >= 0)[0])
    im = int(np.flatnonzero(S0["hit"] < 0)[0]) if (S0["hit"] < 0).any() else ih

    def mutate(field, fn):
        X = dict(F); X["r3"] = dict(F["r3"]); X["r3"][field] = F["r3"][field].copy()
        fn(X["r3"][field])
        return LC.compare(X, F)

    def setv(i, f):
        def g(arr):
            arr[i] = f(arr[i])
        return g

    cases_ = {
        "hit": ("hit", setv(ih, lambda v: v + 1), False),
        "hbin_on_hit": ("hbin", setv(ih, lambda v: (int(v) + 1) % G.NB), False),
        "t": ("t", setv(ih, lambda v: np.nextafter(v, np.float32(1e9))), False),
        "flags_bit0": ("flags", setv(ih, lambda v: v ^ 1), False),
        "flags_bit2": ("flags", setv(ih, lambda v: v ^ 4), False),
        "flags_bit3": ("flags", setv(ih, lambda v: v ^ 8), False),
        "seg": ("seg", setv((ih, 3), lambda v: np.nextafter(v, np.float32(1e9))), False),
        "raw_hbin_on_miss": ("raw_hbin", setv(im, lambda v: (int(v) + 1) % G.NB), True),
        "diag_bit1": ("diag_bit1", setv(ih, lambda v: v ^ 1), True),
    }
    for name, (field, fn, expect_exact) in cases_.items():
        c = mutate(field, fn)
        rd = c["raw_diagnostic"]["r3"]
        sens[name] = dict(exact=c["exact"], expected_exact=expect_exact, ok=c["exact"] == expect_exact,
                          raw_diag_counted=(rd["raw_hbin"] + rd["diag_bit1"]) > 0)
        ok_all &= sens[name]["ok"] and (not expect_exact or sens[name]["raw_diag_counted"])
    res["P6_compare_sensitivity"] = sens
    res["identity_compare_exact"] = LC.compare(F, F)["exact"]
    ok_all &= res["identity_compare_exact"]
    res["all_pass"] = bool(ok_all)
    open(a.out, "w").write(json.dumps(res, indent=1))
    print(json.dumps(dict(case=a.case, all_pass=res["all_pass"])), flush=True)


if __name__ == "__main__":
    main()
