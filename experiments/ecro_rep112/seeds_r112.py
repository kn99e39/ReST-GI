"""WL112 seed-overlap audit (CPU only; imports no renderer, torch or GPU library, so it can run beside a GPU job).

Main-stream frame seeds of every batch since WL111 are launch_seed(s, k) = splitmix64((s << 16) + k) with launch index
k < 2^16. splitmix64 is a bijection and (s, k) -> (s << 16) + k is injective for k < 2^16, so two launches share a
random stream exactly when they share the structured seed s AND the launch index k. The audit therefore compares
structured seeds (and, where they coincide, launch-index ranges), and confirms the claim numerically on the
enumerated launch values.

  WL112 frame seeds     enumerated from the frozen layouts (quality, references, timing, development set, tests),
                        and the quality seeds actually recorded in OUT/final/quality/*.json must equal the layout
  WL111 / WL111A seeds  every integer stored under a key containing "seed" in their evidence JSONs (recorded values,
                        not names), plus their declared family ranges
  shared by design      WL112 trains on WL111's ladder (same frames, re-verified bitwise in Stage B); those seeds must
                        not reach any WL112 evaluation frame or reference
  other RNG domains     torch training seeds, the numpy permutation and bootstrap seeds, Python arm-order shuffles:
                        listed and checked for reuse inside their own domain; a numeric coincidence with a frame seed
                        is reported but is not a shared stream

python seeds_r112.py     -> OUT/final/seeds_audit.json   (exit 1 if a frame-stream overlap is found)
"""
import json
import sys
from pathlib import Path

import common_r112 as K

C, A = K.C, K.A
P = C.read(K.HERE / "protocol" / "rep112.json")
MASK64 = (1 << 64) - 1


def walk_seeds(obj, out, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}/{k}"
            if "seed" in k.lower():
                collect_ints(v, out, p)
            else:
                walk_seeds(v, out, p)
    elif isinstance(obj, list):
        for v in obj:
            walk_seeds(v, out, path)


def collect_ints(v, out, path):
    if isinstance(v, bool):
        return
    if isinstance(v, int):
        out.setdefault(v, path)
    elif isinstance(v, (list, tuple)):
        for x in v:
            collect_ints(x, out, path)
    elif isinstance(v, dict):
        for x in v.values():
            collect_ints(x, out, path)


def recorded(root, pattern="**/*.json", skip=()):
    """{seed: first path} over every JSON below root (values stored under a key containing 'seed')."""
    out, n = {}, 0
    for f in sorted(Path(root).glob(pattern)):
        if any(s in str(f) for s in skip):
            continue
        try:
            d = json.loads(f.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        n += 1
        loc = {}
        walk_seeds(d, loc)
        for s, p in loc.items():
            out.setdefault(s, f"{f.relative_to(root)}:{p}")
    return out, n


def wl112_frame_seeds():
    """{name: (set of structured seeds, max launch index + 1)} from the frozen WL112 layouts."""
    S = {}
    V = P["views"]
    groups = [(0, len(V["historical"])), (1, len(V["historical_K"])), (2, len(V["historical_N"])), (3, len(V["sealed"]))]
    nspp, nrep = len(P["quality"]["spp_grid"]), P["quality"]["replicates"]
    S["eval_static"] = ({K.seed("eval_static", g, vi * 10 + pi, r) for g, nv in groups for vi in range(nv)
                         for pi in range(nspp) for r in range(nrep)}, 1)
    S["eval_edit"] = ({K.seed("eval_edit", 4, vi * 10 + pi, r) for vi in range(len(V["edited_states"]))
                       for pi in range(nspp) for r in range(nrep)}, 1)
    S["ref_new"] = ({K.seed("ref_new", vi, 0, b) for vi in range(len(V["sealed"])) for b in range(48)}
                    | {K.seed("ref_new", vi, 10 + si, b) for si in range(3) for vi in range(2) for b in range(48)}, 8192 // 32)
    rounds = 35
    S["timing"] = ({K.seed("timing", reg, si, i) for reg in (0, 1) for si in range(nspp) for i in range(rounds)}
                   | {K.seed("timing", 2, 0, i) for i in range(rounds)} | {K.seed("timing", 2, 1, i) for i in range(3)}
                   | {K.seed("timing", 3, 0, i) for i in range(rounds)}, 1)
    dev_n = 64                                                    # superset of the development replicates per cell
    S["devset"] = ({K.seed("devset", A.DEV_VIEWS.index(v), si, k) for v in A.DEV_USED for si in range(len(A.DEV_SPP))
                    for k in range(dev_n)}, 1)
    S["test"] = ({K.seed("test", i0, i1, i2) for i0 in range(6) for i1 in range(13) for i2 in range(16)}, 64 // 32)
    return S


def family_range(fams, width=1_000_000):
    return [(b, b + width) for b in fams.values()]


def main():
    out = K.OUT / "final"
    out.mkdir(parents=True, exist_ok=True)
    rep = {"rule": __doc__.strip().splitlines()[2:6]}
    frame = wl112_frame_seeds()
    rep["wl112_frame_sets"] = {k: {"n": len(s), "min": min(s), "max": max(s), "launch_k": k_} for k, (s, k_) in frame.items()}

    # 1. inside WL112: frame families pairwise disjoint (structured), and numerically on launch values
    names = list(frame)
    within = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            within[f"{a}|{b}"] = len(frame[a][0] & frame[b][0])
    rep["within_wl112_structured_overlaps"] = within
    launches = {}
    dup = 0
    for k, (s, kk) in frame.items():
        for x in s:
            for j in range(kk):
                v = C.launch_seed(x, j)
                if v in launches:
                    dup += 1
                launches[v] = k
    rep["within_wl112_launch_values"] = {"n": len(launches), "duplicates": dup}

    # 2. recorded quality seeds equal the layout (complete run only)
    qdir = out / "quality"
    rec_q = set()
    nq = 0
    for f in sorted(qdir.glob("*.json")):
        d = C.read(f)
        nq += 1
        rec_q |= {r["seed"] for r in d.get("reps", [])}
    lay_q = frame["eval_static"][0] | frame["eval_edit"][0]
    rep["quality_recorded"] = {"files": nq, "seeds": len(rec_q), "layout_seeds": len(lay_q),
                               "recorded_not_in_layout": sorted(rec_q - lay_q)[:20], "equal": rec_q == lay_q}

    # 3. against the recorded seeds of WL111 (evidence tree) and WL111A (results tree, final + development)
    all112 = set().union(*(s for s, _ in frame.values()))
    prior = {}
    for name, root, skip in (("WL111", C.ROOT, ()), ("WL111A", A.OUT, ())):
        got, n = recorded(root, skip=skip)
        ov = sorted(all112 & set(got))
        prior[name] = {"json_files": n, "recorded_seed_values": len(got), "overlap_with_wl112_frame_seeds": len(ov),
                       "examples": [(s, got[s]) for s in ov[:10]]}
    wl111_fams = family_range(C.P["seeds"]["families"]) + [(b + C.P["seeds"]["smoke_offset"], b + C.P["seeds"]["smoke_offset"] + 1_000_000)
                                                           for b in C.P["seeds"]["families"].values()]
    wl111a_fams = family_range(A.FAMILIES)
    rng112 = (min(all112), max(all112))
    prior["family_ranges"] = {"wl112_frame_seed_span": rng112,
                              "wl111_ranges_intersecting": [r for r in wl111_fams if r[0] <= rng112[1] and rng112[0] < r[1]],
                              "wl111a_ranges_intersecting": [r for r in wl111a_fams if r[0] <= rng112[1] and rng112[0] < r[1]]}
    rep["prior_batches"] = prior

    # 4. shared by design: the WL111 ladder (training frames of every WL112 arm) never reaches a WL112 evaluation seed
    lad, n = recorded(A.WL111_EVID / "data" / "ladder", "*.json")
    ev = frame["eval_static"][0] | frame["eval_edit"][0] | frame["ref_new"][0]
    rep["training_ladder"] = {"source": "WL111 ladder (reused by design)", "json_files": n, "seeds": len(lad),
                              "overlap_with_wl112_evaluation_or_references": len(set(lad) & ev),
                              "overlap_with_wl112_devset": len(set(lad) & frame["devset"][0])}

    # 5. other RNG domains
    tr = P["training"]["seeds"]
    other = {"torch_training_final": sorted(tr.values()), "torch_training_development": [41_800_001, 41_800_002],
             "torch_training_wl111": C.P["seeds"]["training_realizations"], "torch_training_wl111a_S111A": [17_950_021, 17_950_022],
             "numpy_patch_permutation": [41_990_001], "numpy_bootstrap_wl112": [P["decision"]["bootstrap_seed"]],
             "numpy_bootstrap_wl111a": [17_990_111], "numpy_bootstrap_wl111": [C.P["seeds"]["bootstrap"]],
             "python_timing_order_wl112": sorted(K.seed("timing", 9, i, 0) for i in range(3))}
    vals = [v for k, vs in other.items() for v in vs]
    rep["other_domains"] = {"seeds": other,
                            "final_vs_development_training_distinct": not (set(tr.values()) & {41_800_001, 41_800_002}),
                            "values_reused_across_entries": sorted({v for v in vals if vals.count(v) > 1}),
                            "numeric_coincidence_with_wl112_frame_seeds": sorted(set(vals) & all112)}

    bad = (any(within.values()) or dup or prior["WL111"]["overlap_with_wl112_frame_seeds"]
           or prior["WL111A"]["overlap_with_wl112_frame_seeds"] or prior["family_ranges"]["wl111_ranges_intersecting"]
           or prior["family_ranges"]["wl111a_ranges_intersecting"] or rep["training_ladder"]["overlap_with_wl112_evaluation_or_references"]
           or rep["other_domains"]["values_reused_across_entries"])
    rep["frame_stream_overlap_found"] = bool(bad)
    C.write(out / "seeds_audit.json", rep)
    print(json.dumps({k: rep[k] for k in ("within_wl112_launch_values", "quality_recorded", "frame_stream_overlap_found")}))
    print(json.dumps(rep["prior_batches"], default=str)[:1500])
    print(json.dumps(rep["training_ladder"]), json.dumps(rep["other_domains"]["values_reused_across_entries"]),
          json.dumps(rep["other_domains"]["numeric_coincidence_with_wl112_frame_seeds"]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
