"""tables.py SCENE OUT.json ARM: worklog 178: what the pair tables alone add to the device memory of a renderer, in a place that both arms reach (BMW27's dense arm runs out of memory in its first build, frames.py;
so the rejection condition's "peak on BMW27" has no dense number there). The renderer is made as in frames.py, with the scene's generator; then nothing of a build is done but what the tables need: the relation
is brought up to date (LinkCoupling.update) and the generator's geometry is asked (LinkCoupling.patch_geometry -> form_factors -> ClusterRelation.shares), at rest and through twelve edits (the motion of
scenes178.py). ARM: dense_<run> | sparse_<run>.

A row of OUT.json:
  base_gib        torch's allocated device memory after the renderer was made and the relation updated once at rest (no table yet)
  rest            after the geometry was asked at rest: now_gib, rise_gib (now - base), peak_rise_gib (the peak since base - base)
  edits           the same after twelve edits (peak since base, through every update of the relation and every asking)
  tables_mb       what the tables (8 P P bytes) or the sparse form (Pairs.nbytes) hold
  product_ms, tokens_ms, shares_ms   one product F @ x for x [P, 128], the generator's tokens (three products), the filling: medians of 20"""
import json, sys, time
from pathlib import Path
from scenes178 import load, free
name, out, ARM = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
L = load(name)
import numpy as np, torch
from coflo.transport.cluster_relation import Pairs
wait, now, GIB = torch.cuda.synchronize, time.perf_counter, 2 ** 30
P, T0 = int(L.carrier.NP), time.time()
way, run = ARM.split("_")
pairs = "sparse" if way == "sparse" else "dense"


def say(*a):
    print(f"[{time.time() - T0:6.1f}]", *a, f"| torch {torch.cuda.memory_allocated() / GIB:.3f} GiB now, {torch.cuda.max_memory_allocated() / GIB:.3f} at most", flush=True)


def med(f, n=20):
    t = []
    for _ in range(n + 3):
        wait(); a = now(); f(); wait(); t.append(1e3 * (now() - a))
    return round(float(np.median(t[3:])), 3)


rows = json.loads(out.read_text()) if out.is_file() else []
row = dict(scene=name, arm=ARM, pairs=pairs, run=int(run), patches=P, price=L.price, fits=True, dense_tables_mb=round(8 * P * P / 1e6, 1))
rows = [q for q in rows if q["arm"] != ARM] + [row]
stage = "making the renderer"
try:
    with torch.no_grad():
        L.rest(); free(); torch.cuda.reset_peak_memory_stats()
        r = L.renderer(pairs)
        rel = r.coupling.rel
        assert rel.pairs == pairs, rel.pairs
        wait(); row["made"] = dict(peak_gib=torch.cuda.max_memory_allocated() / GIB, now_gib=torch.cuda.memory_allocated() / GIB); say(ARM, "made")

        def relation():
            r.coupling._tables.pop("geometry", None); r._follow(); r.coupling.update()

        def geometry():
            g = r.coupling.patch_geometry(*r.local)
            for _ in range(4):
                if rel.settle():
                    break
                r.coupling._tables.pop("geometry", None); g = r.coupling.patch_geometry(*r.local)
            return g

        def level(base):
            wait(); n, p = torch.cuda.memory_allocated() / GIB, torch.cuda.max_memory_allocated() / GIB
            return dict(now_gib=n, rise_gib=n - base, peak_gib=p, peak_rise_gib=p - base)
        stage = "the relation at rest"
        relation(); free(); wait()
        assert rel._F is None and rel._far is None and rel._sparse is None                  # nothing of the tables is there before they are asked for
        base = row["base_gib"] = torch.cuda.memory_allocated() / GIB
        torch.cuda.reset_peak_memory_stats()
        stage = "the tables at rest"
        g = geometry()
        assert isinstance(g.F, Pairs) == (pairs == "sparse") and (rel._F is None) == (pairs == "sparse")
        row["rest"] = level(base); say(ARM, "tables at rest", json.dumps(row["rest"]))
        json.dump(rows, open(out, "w"), indent=1)
        stage = "the tables through twelve edits"
        for k in range(12):
            L.place(k); relation(); g = geometry()
        row["edits"] = level(base); say(ARM, "tables through twelve edits", json.dumps(row["edits"]))
        row["tables_mb"] = round(g.F.nbytes() / 1e6, 1) if pairs == "sparse" else round(sum(x.numel() * 4 for x in (rel._F, rel._far)) / 1e6, 1)
        row.update(links=rel.held, links_standing=rel.stood, entries=rel.count)
        if pairs == "sparse":
            row.update(places=g.F.places, places_standing=g.F.stood)
        else:                                                           # (row by row: (F != 0).sum() makes P x P numbers of 64 bits, 2.35 GiB for BMW27, and that, not the renderer, ran out of memory at 01:02)
            stage = "counting the filled places (the script's own)"
            row["filled"] = sum(int(torch.count_nonzero(g.F[i:i + 1024])) for i in range(0, P, 1024))
        json.dump(rows, open(out, "w"), indent=1)
        stage = "the products"
        before, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, True          # (as KeptFactors asks for the tokens)
        x = torch.randn(P, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
        row["product_ms"] = med(lambda: g.F @ x)
        row["tokens_ms"] = med(lambda: getattr(r.factors, "model", r.factors).tokens(g))
        torch.backends.cuda.matmul.allow_tf32 = before
        row["shares_ms"] = med(lambda: rel.shares(P))
        rel.settle()
        row["after_products"] = level(base)
except torch.OutOfMemoryError as e:
    row.update(fits=False, failed_at=stage, out_of_memory=str(e).split(". GPU")[0][-70:], in_use_gib=torch.cuda.memory_allocated() / GIB)
    out.with_name(f"{out.stem}_{ARM}_memory.txt").write_text(torch.cuda.memory_summary(), encoding="utf8")
    say(ARM, "OUT OF MEMORY at", stage)
say(ARM, json.dumps(row))
json.dump(rows, open(out, "w"), indent=1)
say("OK")
sys.stdout.flush()
import os
os._exit(0)
