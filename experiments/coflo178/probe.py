"""probe.py SCENE OUT.json: worklog 178: the pair table of one relation held in both ways, at two arrangements of a motion: how many places are filled, whether the sparse form gives the table, the products and the row
sums of the dense one, what each holds, and what the steps cost that differ: filling (dense: copy of the standing table and three kernels; sparse: count, fill, sums), one product F @ x for x [P, 128] (dense by the
tensor cores as the renderer has it, dense in full float32, the sparse kernel by four columns a lane, the one by one column a lane, cuSPARSE on a CSR table), and the generator's tokens (three products) with each."""
import json, sys, time
from scenes178 import load, free, gb, OUT
name, out = sys.argv[1], sys.argv[2]
L = load(name)
import numpy as np, torch
wait, now = torch.cuda.synchronize, time.perf_counter


def med(f, n=20):
    t = []
    for _ in range(n + 3):
        wait(); a = now(); f(); wait(); t.append(1e3 * (now() - a))
    return round(float(np.median(t[3:])), 3)


def tf32(on, f):
    def g():
        before, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, on
        try:
            return f()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = before
    return g


r = L.renderer("dense")
for k in range(8):
    L.place(k); r.update()
rel, rows = r.coupling.rel, {}
P, model = rel.P, r.factors.model
print("relation:", type(rel).__name__, "| pairs", rel.pairs, "| factors", type(r.factors).__name__, flush=True)
for step, k in (("moved", 5), ("moved again", 9)):
    L.place(k); r.update(); rel.settle()
    F = rel.shares(P).clone()
    x = torch.randn(P, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    want, sums = tf32(False, lambda: F @ x)(), F.sum(1)
    rel.pairs, rel._known = "sparse", False
    a = now(); S = rel.shares(P); n = S.places; first = 1e3 * (now() - a)
    got, D = S @ x, S.dense()
    one = torch.empty_like(x)
    parts = S.begin0, S.col0, S.val0, S.begin1, len(S.col1), S.col1, S.val1, x, one
    rel.program.pairs_times_one(P * 128, 128, *parts)
    per_row = (S.begin0[1:] - S.begin0[:-1] + S.begin1[1:] - S.begin1[:-1]).float()
    row = rows[step] = dict(patches=P, filled=int((F != 0).sum()), filled_sparse=int((D != 0).sum()), places=n, places_standing=S.stood, share=round(float((F != 0).sum()) / P ** 2, 4),
                            table_difference=float((D - F).abs().max()), table_largest=float(F.max()), product_difference=float((got - want).abs().max()), product_one_difference=float((one - want).abs().max()),
                            product_tensor_cores_difference=float((tf32(True, lambda: F @ x)() - want).abs().max()), product_largest=float(want.abs().max()),
                            sums_difference=float((S.sum(1) - sums).abs().max()), sums_largest=float(sums.max()), sparse_mb=round(S.nbytes() / 1e6, 1), dense_mb=round(8 * P * P / 1e6, 1),
                            links=rel.held, links_standing=rel.stood, entries=rel.count, row_mean=round(float(per_row.mean()), 1), row_most=int(per_row.max()), first_sparse_ms=round(first, 2))
    del D
    t = row["ms"] = dict(sparse_fill=med(S.move), sparse_product=med(lambda: S @ x), sparse_product_one=med(lambda: rel.program.pairs_times_one(P * 128, 128, *parts)),
                         dense_product_tensor_cores=med(tf32(True, lambda: F @ x)), dense_product=med(tf32(False, lambda: F @ x)))
    try:
        C = F.to_sparse_csr()
        t["cusparse_product"] = med(lambda: torch.sparse.mm(C, x)); row["cusparse_difference"] = float((torch.sparse.mm(C, x) - want).abs().max()); del C
    except Exception as e:                                               # noqa: BLE001
        t["cusparse_product"] = str(e)[:80]
    geo = r.coupling.patch_geometry(*r.local)
    held = geo.F
    with torch.no_grad():
        tokens = {}
        for way, table, cores in (("dense_tensor_cores", F, True), ("dense", F, False), ("sparse", S, True)):
            geo.F = table
            tokens[way] = tf32(cores, lambda: model.tokens(geo))()
            t[f"tokens_{way}"] = med(tf32(cores, lambda: model.tokens(geo)))
        geo.F = held
    size = tokens["dense"].norm(dim=1)
    row["tokens_sparse_against_dense"] = float(((tokens["sparse"] - tokens["dense"]).norm(dim=1) / size).max())
    row["tokens_tensor_cores_against_dense"] = float(((tokens["dense_tensor_cores"] - tokens["dense"]).norm(dim=1) / size).max())
    rel.pairs, rel._known = "dense", False
    rel.shares(P)
    t["dense_fill"] = med(lambda: rel.shares(P))
    t["dense_fill_copy_alone"] = med(lambda: rel._F.copy_(rel._far))
    print(step, json.dumps(row), flush=True)
    json.dump(rows, open(out, "w"), indent=1)
    del F, S, got, want, one, parts, tokens
    rel._sparse = None
    free()
print("torch at most %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
sys.stdout.flush()
import os
os._exit(0)
