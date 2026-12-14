"""WL131 B1-Q static coupling evaluation of one case (GR-H1 / GR-H2 / GR-H5 equal-budget and budget ladder).
python run_b1_131.py CASE OUT_DIR --seeds S [S ...] [--n-eval 1024] [--kappa-dense 512] [--budgets 512 256 128] [--cap 1024]
                     [--table-seed 131400] [--dense-seed 131700] [--eval-seed 131500]
Writes OUT_DIR/b1_CASE.json (+ .npz with the physical E1 of every arm / seed). Resumable per case (skips if the JSON exists)."""
import envb1_131 as EB  # noqa: F401  (must be first)
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import gr131 as G
import eval_b1_131 as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n-eval", type=int, default=1024); ap.add_argument("--kappa-dense", type=int, default=512)
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 256, 128]); ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--table-seed", type=int, default=131400); ap.add_argument("--dense-seed", type=int, default=131700)
    ap.add_argument("--eval-seed", type=int, default=131500); ap.add_argument("--tmax", type=int, default=64)
    ap.add_argument("--fields", nargs="+", default=["physical", "diffuse", "lobe"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    js = a.out / f"b1_{a.case}.json"
    if js.exists():
        print("exists", js); return
    T = {}
    res = dict(case=a.case, env=EB.device(), args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()})
    ci = V.CASE_INDEX[a.case]
    case = V.B1Case(a.case, a.cap, a.n_eval, a.eval_seed)
    R, N = case.recv, case.N
    res.update(N=N, n_eval=len(R), t_build=case.t_build, t_hierarchy=case.t_hierarchy, nodes=case.H.M)
    t0 = time.perf_counter(); tabs = case.tables(512, a.table_seed + 1000 * ci); T["tables"] = time.perf_counter() - t0
    t0 = time.perf_counter(); dense = V.DenseB1(case, R, a.kappa_dense, a.dense_seed + 1000 * ci); T["dense_trace"] = time.perf_counter() - t0
    keyed = {f: dense.keyed(tabs[f], N) for f in a.fields}
    D = {f: 0.5 * (keyed[f][2][0] + keyed[f][2][1]) for f in a.fields}
    res["dense_precision"] = {f: float(np.abs(keyed[f][2][0] - keyed[f][2][1]).sum() / max(np.abs(keyed[f][2][1]).sum(), 1e-30))
                              for f in a.fields}
    res["dense_hit_fraction"] = float((dense.hit >= 0).mean())
    torch.cuda.reset_peak_memory_stats()
    recs, fp = case.discover(R)
    res["discovery_eval_receivers"] = dict(recs["stats"], seconds=recs["seconds"], peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    arms, e1s = {}, {}

    def score(name, r, tr, extra=None):
        out = {}
        for f in a.fields:
            E1, code, _ = V.e1_and_keys(R, r, tr, tabs[f], N)
            A, nk = V.observed_dense(keyed[f][0], keyed[f][1], code, len(R), N)
            out[f] = dict(V.metrics(E1, D[f], A), keys=nk)
            if f == a.fields[0]:
                e1s[name] = E1.astype(np.float32)
        if extra:
            out.update(extra)
        arms[name] = out

    def endpoint(tr):
        """Endpoint correspondence: the stored end point of every hit ray lies in its hit patch's posed AABB (+1 mm)."""
        h = tr["hit"] >= 0
        e = tr["seg"][h, 3:].astype(np.float64); p = tr["hit"][h].astype(np.int64)
        ok = np.all((e >= case.px.lo[p] - 1e-3) & (e <= case.px.hi[p] + 1e-3), 1)
        return dict(hit_rays=int(h.sum()), endpoint_outside_patch_box=int((~ok).sum()))

    def run(name, r, extra=None):
        t0 = time.perf_counter(); tr = case.trace(r, seg=True); dt = time.perf_counter() - t0
        score(name, r, tr, dict(extra or {}, trace_seconds=dt, rays=int(len(r["pid"])),
                                miss_or_nopatch=float((tr["hit"] < 0).mean()), endpoint=endpoint(tr)))

    run("R0", V.arm_native(case.ctx, R))
    for s in a.seeds:
        for K in a.budgets:
            kap = K // G.NB
            for kind in ("SA", "A"):
                run(f"R1_{kind}_{K}_s{s}", V.arm_rcontrol(N, R, kind, s + 7 * K, K // 64))
            t0 = time.perf_counter(); r3, counts = V.arm_r3(R, recs, fp, s, case.dev, K); ta = time.perf_counter() - t0
            run(f"R3_{K}_s{s}", r3, dict(alloc_seconds=ta, counts_max=int(counts.max()), uniform_receivers=int((counts == kap).all(1).sum())))
            t0 = time.perf_counter(); r4, st4, _ = V.arm_r4(case, R, recs, fp, s, K, a.tmax); ta = time.perf_counter() - t0
            run(f"R4_{K}_s{s}", r4, dict(st4, alloc_seconds_incl_pilot_trace=ta))
        print("seed", s, "done", flush=True)
    # seed-mean (expectation) errors
    exp = {}
    for base in sorted({k.rsplit("_s", 1)[0] for k in e1s if "_s" in k}):
        keys_ = [k for k in e1s if k.rsplit("_s", 1)[0] == base]
        M = np.mean([e1s[k] for k in keys_], 0)
        f = a.fields[0]
        s_ = max(D[f].sum(), 1e-30)
        per = np.array([e1s[k].sum() - D[f].sum() for k in keys_]) / s_
        exp[base] = dict(n=len(keys_), mean_l1=float(np.abs(M - D[f]).sum() / s_), mean_signed=float((M - D[f]).sum() / s_),
                         signed_se=float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else None)
    res["expectation_physical"] = exp
    res["arms"] = arms
    res["timing"] = T
    res["tables_seconds"] = {k: v for k, v in tabs.items() if k.endswith("__seconds")}
    np.savez_compressed(a.out / f"b1_{a.case}_E1physical.npz", R=R, D=D[a.fields[0]], **{k: v for k, v in e1s.items()})
    tmp = js.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(js)
    print("done", js, flush=True)


if __name__ == "__main__":
    main()
