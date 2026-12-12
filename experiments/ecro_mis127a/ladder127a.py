"""WL127A evaluation-predictor precision ladder (evaluation side only; training targets are untouched).

A half of an independent Balance MIS predictor is the accepted-count-weighted pool of 512-proposal-per-slot whole-table chunks
of one panel (protocol127a.json evaluation_predictor_ladder). Chunks are produced by the unchanged dataset127 process pool and
pilot127.bank (one deterministic file per seed; resumable). Writes <root>/<scene>/ladder.json.

    python ladder127a.py ROOT PRIOR SCENE [--workers N]      ROOT = WL127A results, PRIOR = WL127 results (read-only)
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ecro_mis127"))

CHUNK = 512
TIERS = (512, 2048, 4096)
CAP = .35
PILOT, VALIDATION = (0, 5), (12, 13, 14, 15)
COMPONENTS = ("whole", "single", "global")
SEED_OFFSET = 0          # development runs only (test127a); evidence uses 0


def chunk_seed(kind, panel, half, chunk):
    lr3 = kind == "lr3"
    if chunk == 0 and panel in PILOT:
        return SEED_OFFSET+1278000000+100000*lr3+1000*panel+100+half        # WL127 pilot reference_{half}
    if chunk == 0:
        return SEED_OFFSET+1280000000+1000000*lr3+800000+10*panel+half      # frozen dataset127 validation bank
    return SEED_OFFSET+1274000000+100000*lr3+1000*panel+100*half+chunk


def chunk_path(root, prior, kind, panel, half, chunk):
    if chunk == 0 and panel in PILOT:
        return prior/kind/f"pilot_panel{panel:02d}"/f"reference_{half}.npz"
    if chunk == 0:
        return root/kind/"banks"/f"validation_{panel:02d}_{half}.npz"
    return root/kind/"ladder"/f"panel{panel:02d}_h{half}_c{chunk}.npz"


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def pool_chunks(records):
    """Per-slot accepted-count-weighted mean of chunk means (float64), summed counts, maximum single-sample contribution."""
    n = np.sum([r["counts"].astype(np.int64) for r in records], 0)
    out = dict(counts=n, maximum=np.max([r["maximum"] for r in records], 0))
    for key in ("f2", "fhF"):
        total = np.sum([r[key].astype(np.float64)*r["counts"][:, None] for r in records], 0)
        out[key] = total/np.maximum(n[:, None], 1)
    return out


def rel(x, y):
    return float(np.abs(x-y).sum(dtype=np.float64)/max(float(np.abs(y).sum(dtype=np.float64)), 1e-30))


def pieces(r):
    return r["f2"]+r["fhF"], r["f2"], r["fhF"]


def top_share(values, fraction):
    k = max(1, int(len(values)*fraction))
    return float(np.partition(values, -k)[-k:].sum()/max(values.sum(), 1e-30))


def half_records(root, prior, kind, panel, half, tier):
    records = []
    for c in range(tier//CHUNK):
        r = load(chunk_path(root, prior, kind, panel, half, c))
        assert int(r["seed"]) == chunk_seed(kind, panel, half, c) and int(r["spp"]) == CHUNK and str(r["arm"]) == "mis"
        records.append(r)
    return records


def stats(records_a, records_b, nb):
    a, b = pool_chunks(records_a), pool_chunks(records_b)
    pa, pb = [np.stack(pieces(x)) for x in (a, b)]
    out = dict(split_rel_l1={}, symmetric_rel_l1={}, signed_energy_difference={})
    for i, c in enumerate(COMPONENTS):
        out["split_rel_l1"][c] = rel(pa[i], pb[i])
        out["symmetric_rel_l1"][c] = float(np.abs(pa[i]-pb[i]).sum()/max(.5*(pa[i].sum()+pb[i].sum()), 1e-30))
        out["signed_energy_difference"][c] = float((pa[i].sum()-pb[i].sum())/max(pb[i].sum(), 1e-30))
    wa, wb = pa[0].sum(1), pb[0].sum(1)
    za, zb = wa == 0, wb == 0
    out.update(zero_slot_fraction=[float(za.mean()), float(zb.mean())], zero_both_fraction=float((za & zb).mean()),
               no_accepted_fraction=[float((a["counts"] == 0).mean()), float((b["counts"] == 0).mean())],
               support_jaccard=float((~za & ~zb).sum()/max((~za | ~zb).sum(), 1)),
               top_0p1pct_slot_share=[top_share(wa, .001), top_share(wb, .001)],
               top_1pct_patch_share=[top_share(w.reshape(-1, nb).sum(1), .01) for w in (wa, wb)],
               max_sample_share=[float(x["maximum"].max()/max(float((pieces(x)[0].sum(1)*x["counts"]).sum()), 1e-30)) for x in (a, b)],
               accepted=[int(a["counts"].sum()), int(b["counts"].sum())],
               proposals_per_half=int(len(records_a)*CHUNK*len(wa)),
               seconds=[float(sum(float(r["seconds"]) for r in rs)) for rs in (records_a, records_b)])
    if len(records_a) >= 2:
        within = []
        for rs, pooled in ((records_a, pa[0]), (records_b, pb[0])):
            stack = np.stack([pieces(r)[0].astype(np.float64) for r in rs])
            within.append(dict(chunk_variance_norm=float(stack.var(0, ddof=1).sum()/max(np.square(pooled).sum(), 1e-30)),
                               chunk_pair_rel_l1=float(np.mean([rel(stack[j], stack[j+1]) for j in range(0, len(rs)-1, 2)]))))
        out["within_half"] = within
    return out, a, b


def zero_classes(first_a, final_a, final_b):
    """Zero classes on whole slots: first_a = half 0 at 512 (chunk 0), final = both halves at the final tier."""
    w512 = pieces(first_a)[0].sum(1)
    fa, fb = pieces(final_a)[0].sum(1), pieces(final_b)[0].sum(1)
    pooled = fa+fb
    no_support = (final_a["counts"] == 0) & (final_b["counts"] == 0)
    unresolved_zero = (pooled == 0) & ~no_support
    sampled = (w512 == 0) & (pooled > 0)
    return dict(no_accepted_sample_fraction=float(no_support.mean()),
                zero_in_both_halves_at_final_fraction=float(unresolved_zero.mean()),
                zero_at_512_positive_at_final_fraction=float(sampled.mean()),
                zero_at_512_positive_at_final_energy_share=float(pooled[sampled].sum()/max(pooled.sum(), 1e-30)),
                note="zero in both halves at the final tier is unresolved, not inferred physically zero")


def produce_chunks(root, prior, kind, panels, tier, workers):
    import dataset127 as D
    jobs = []
    for c in range(tier//CHUNK):                     # chunk-major order: lower tiers complete first
        for p in panels:
            for h in (0, 1):
                path = chunk_path(root, prior, kind, p, h, c)
                if c == 0 and p in PILOT:
                    assert path.exists(), path      # WL127 evidence, never regenerated
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                jobs.append(("bank", str(path), p, CHUNK, chunk_seed(kind, p, h, c), "mis"))
    D.produce(str(root/kind/"scene.xml"), jobs, workers)


def fixture(root, prior, kind):
    """Copy the qualified WL127 fixture (scene.xml, scene.json, panel meshes); prepare() re-validates every hash."""
    import shutil
    from scene127 import prepare
    src, dst = prior/kind, root/kind
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if (f.name in ("scene.xml", "scene.json") or f.suffix == ".ply") and not (dst/f.name).exists():
            shutil.copy2(f, dst/f.name)
    return prepare(dst, kind)


def run(root, prior, kind, workers):
    from area127 import T
    from scene127 import digest, save
    identity = fixture(root, prior, kind)
    nb = T.P.NB
    panels = PILOT+VALIDATION
    final = {p: (TIERS[-1] if kind == "bmw" else CHUNK) for p in panels}
    produce_chunks(root, prior, kind, [p for p in panels if final[p] > CHUNK or p not in PILOT], max(final.values()), workers)
    result = dict(scene=kind, fixture=identity["derived_xml"], chunk=CHUNK, tiers=list(TIERS), cap=CAP, panels={})

    def measure(p):
        row = dict(final_tier=final[p], tiers={})
        first_a = None
        for tier in TIERS:
            if tier > final[p]:
                break
            ra, rb = (half_records(root, prior, kind, p, h, tier) for h in (0, 1))
            row["tiers"][str(tier)], a, b = stats(ra, rb, nb)
            if first_a is None:
                first_a = pool_chunks(ra[:1])
            row["seeds"] = {f"half{h}": [chunk_seed(kind, p, h, c) for c in range(tier//CHUNK)] for h in (0, 1)}
            row["chunk_sha256"] = {f"half{h}": [digest(chunk_path(root, prior, kind, p, h, c)) for c in range(tier//CHUNK)]
                                   for h in (0, 1)}
        row["zero_classes_final"] = zero_classes(first_a, a, b)
        whole = row["tiers"][str(final[p])]["split_rel_l1"]
        row["qualified_whole"] = bool(whole["whole"] <= CAP)
        row["component_label"] = {c: ("qualified" if whole[c] <= CAP else "unresolved") for c in COMPONENTS}
        return row

    for p in panels:
        result["panels"][str(p)] = measure(p)
    # LR3 extension rule: a panel above the cap at 512 goes through the same ladder to 4,096.
    extend = [p for p in panels if not result["panels"][str(p)]["qualified_whole"] and final[p] < TIERS[-1]]
    if extend:
        for p in extend:
            final[p] = TIERS[-1]
        produce_chunks(root, prior, kind, extend, TIERS[-1], workers)
        for p in extend:
            result["panels"][str(p)] = measure(p)
        result["extended_panels"] = extend
    pilot_ok = all(result["panels"][str(p)]["qualified_whole"] for p in PILOT)
    val_ok = all(result["panels"][str(p)]["qualified_whole"] for p in VALIDATION)
    result.update(predictor="PREDICTOR_QUALIFIED" if pilot_ok else "PRECISION_UNRESOLVED",
                  validation="VALIDATION_QUALIFIED" if val_ok else "VALIDATION_PRECISION_UNRESOLVED",
                  final_tier={str(p): final[p] for p in panels}, workers=workers)
    save(root/kind/"ladder.json", result)
    print("LADDER", kind, result["predictor"], result["validation"],
          {p: round(v["tiers"][str(v["final_tier"])]["split_rel_l1"]["whole"], 4) for p, v in result["panels"].items()}, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("prior", type=Path)
    ap.add_argument("scene", choices=("bmw", "lr3"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    run(a.root, a.prior, a.scene, a.workers)
