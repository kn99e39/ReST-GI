"""WL127A focused tests (development root; dev seeds = frozen + 700,000,000; reduced budgets; nothing here is evidence).

    python test127a.py seeds      DEV                     seed disjointness and stream separation (CPU)
    python test127a.py pool       DEV                     accepted-count-weighted pooling on synthetic chunks (CPU)
    python test127a.py ladder     DEV DEVPRIOR SCENE      ladder127a at chunk 8 / tiers 8, 16, 32 (pilot panel 0 = dev pilot halves)
    python test127a.py own        DEV DEVPRIOR SCENE      own127a on the dev ladder and the dev pilot replicas (4 proposals)
    python test127a.py mini       DEV DEVPRIOR SCENE      dataset127a reduced: validation items = ladder halves x scale, arm pairing,
                                                          trainer init / order equality, independent evaluation reproducible
    python test127a.py render     DEV DEVPRIOR SCENE      render127a on the mini runs (64 x 36), oracle tables at the ladder tier
    python test127a.py decision   DEV PRIOR MANIFEST      authentication of the real WL127 evidence; phase A decision branches
    python test127a.py throughput DEV                     3 workers x 3 full 512-proposal BMW27 chunks (dev seeds): wall time
    python test127a.py othergpu   DEV                     on the other host GPU: the same 3 chunks with 2 workers, compared
DEVPRIOR = the vislab70 check root (~/rest_mis127_dev70/results): dev pilot banks of panel 0 (replicas 4, halves 8 proposals).
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
FROZEN = (HERE.parent/"ecro_mis127").resolve()          # a symlink on the servers; siblings live beside the target
sys.path.insert(0, str(FROZEN))
sys.path.insert(0, str(HERE))
DEV_OFFSET = 700_000_000


def dev_ladder():
    import ladder127a as L
    L.CHUNK, L.TIERS, L.PILOT, L.SEED_OFFSET = 8, (8, 16, 32), (0,), DEV_OFFSET
    return L


def report(path, value):
    from scene127 import save
    save(path, value)


def seeds(dev, *_):
    import ladder127a as L
    used = {}

    def add(tag, s):
        assert s not in used, (tag, s, used.get(s))
        used[s] = tag
    ladder = set()
    for kind in ("bmw", "lr3"):
        lr3 = kind == "lr3"
        halves = {}
        for p in L.PILOT+L.VALIDATION:
            for h in (0, 1):
                halves[(p, h)] = {L.chunk_seed(kind, p, h, c) for c in range(L.TIERS[-1]//L.CHUNK)}
                for s in halves[(p, h)]:
                    add(f"ladder {kind} {p} {h}", s)
                    ladder.add(s)
            assert not (halves[(p, 0)] & halves[(p, 1)])
        domain = 1280000000+1000000*lr3
        for item in range(128):
            for j in range(4):
                add(f"train {kind}", domain+item*10+j)
        for p in (0, 5):
            for r in range(4):
                add(f"pilot replica {kind}", 1278000000+100000*lr3+1000*p+r)
        for i in range(4):
            for rep in range(8):
                add(f"physical {kind}", 1277100000+100*i+rep+10000*lr3)
        for index in range(16, 20):
            off = 1289900000+lr3*10000+100*index
            for r in (0, 1):
                add(f"render oracle {kind}", off+r)
            for view in range(4):
                for r in (0, 1):
                    add(f"render physical {kind}", off+10+view*4+r)
                add(f"render frame {kind}", off+50+view)
    for i in range(20):
        add("source (both scenes)", 1279250000+i)
    assert all(s+DEV_OFFSET not in used for s in list(used)), "a development seed coincides with an evidence seed"
    assert L.TIERS[-1]//4 < 1000003                     # initstate = seed x 1000003 + batch index: disjoint for distinct seeds
    out = dict(seeds=len(used), ladder=len(ladder), pilot_chunk0_inherited=True, distinct=True)
    report(dev/"test_seeds.json", out)
    print(out)


def pool(dev, *_):
    import ladder127a as L
    rng = np.random.default_rng(5)
    chunks, sums, counts = [], [], []
    for _ in range(5):
        n = rng.integers(0, 6, size=1000)
        s = rng.exponential(size=(1000, 3))*n[:, None]
        sums.append(s); counts.append(n)
        mean = (s/np.maximum(n[:, None], 1)).astype(np.float32)
        chunks.append(dict(f2=mean, fhF=2*mean, counts=n, maximum=rng.random(1000).astype(np.float32)))
    pooled = L.pool_chunks(chunks)
    exact = np.sum(sums, 0)/np.maximum(np.sum(counts, 0)[:, None], 1)
    naive = np.mean([c["f2"].astype(np.float64) for c in chunks], 0)
    err = float(np.abs(pooled["f2"]-exact).max()/np.abs(exact).max())
    assert err < 1e-6 and np.abs(naive-exact).max() > 1e-2, err          # the test separates weighted from naive pooling
    assert (pooled["counts"] == np.sum(counts, 0)).all()
    assert np.allclose(pooled["fhF"], 2*pooled["f2"])
    report(dev/"test_pool.json", dict(max_rel_err=err, naive_differs=float(np.abs(naive-exact).max())))


def ladder(dev, prior, kind):
    L = dev_ladder()
    tick = time.perf_counter()
    res = L.run(dev, prior, kind, 2)
    # The tier-8 pilot statistic equals the WL127 pilot computation on the same two halves.
    pilot = json.loads((prior/kind/"pilot.json").read_text())["panels"]["0"]["split_rel_l1"]
    mine = res["panels"]["0"]["tiers"]["8"]["split_rel_l1"]
    for c in L.COMPONENTS:
        assert abs(mine[c]-pilot[c]) <= 1e-6*max(pilot[c], 1), (c, mine[c], pilot[c])
    # Pooled tier-16 half equals a manual accepted-count pool of its two chunk files.
    recs = L.half_records(dev, prior, kind, 12, 1, 16)
    manual = sum(r["f2"].astype(np.float64)*r["counts"][:, None] for r in recs)/np.maximum(sum(r["counts"] for r in recs)[:, None], 1)
    assert np.abs(L.pool_chunks(recs)["f2"]-manual).max() == 0
    for p, row in res["panels"].items():
        for tier, st in row["tiers"].items():
            assert st["proposals_per_half"] == int(tier)*len(L.load(L.chunk_path(dev, prior, kind, int(p), 0, 0))["counts"])
    report(dev/f"test_ladder_{kind}.json", dict(seconds=time.perf_counter()-tick, predictor=res["predictor"],
                                                validation=res["validation"], extended=res.get("extended_panels", []),
                                                pilot_match=True))


def own(dev, prior, kind):
    dev_ladder()
    import own127a as O
    O.REPLICA_SPP = 4
    res = O.run(dev, prior, kind)
    row = res["panels"]["0"]
    for key, st in row["strata"].items():
        for term in ("whole", "single", "global"):
            for q in ("wpp", "wpt", "wtt", "wdd", "p", "t"):
                total = sum(c[term][q] for c in st["classes"].values())
                assert abs(total-1) < 1e-9 or total == 0, (key, term, q, total)
        assert abs(sum(c["slot_fraction"] for c in st["classes"].values())-1) < 1e-12
    for key, g in row["gamma"].items():
        assert all(np.isfinite(g[n]["own"]["common_gamma"]) for n in ("pooled", "half0", "half1"))
    report(dev/f"test_own_{kind}.json", dict(label=res["label"], keys=sorted(row["gamma"])))


def mini(dev, prior, kind):
    dev_ladder()
    import dataset127 as D
    import dataset127a as DA
    import test127 as T7
    orig = D.configurations
    D.configurations = lambda k, split, count: orig(k, split, count)[:2 if split == "train" else 1]
    D.TRAIN_SPP, D.SEED_OFFSET = 4, DEV_OFFSET
    tick = time.perf_counter()
    dst = DA.materialize(dev, prior, kind)
    out = dict(dataset_seconds=time.perf_counter()-tick)
    lad = json.loads((dev/kind/"ladder.json").read_text())
    import ladder127a as L
    with np.load(dst/"validation"/"val"/"g000.npz") as z:
        config = json.loads(str(z["emitters"]))
        for j, c in enumerate(config):
            p, v = c["panel"], c["scale"]
            halves = [L.pool_chunks(L.half_records(dev, prior, kind, p, h, lad["final_tier"][str(p)])) for h in (0, 1)]
            for key, h in (("f2", 0), ("fhF", 0), ("f2b", 1), ("fhFb", 1)):
                ref = (halves[h][key.rstrip("b")].reshape(z[key][j].shape)*v).astype(np.float32)
                assert np.array_equal(z[key][j], ref), (key, p)
    meta = json.loads((dst/"dataset.json").read_text())
    for name in meta["train_hashes"]["nee"]:
        with np.load(dst/"nee"/"train"/name) as a, np.load(dst/"mis"/"train"/name) as b:
            for key in ("s", "counts", "emitters", "K_star"):
                np.testing.assert_array_equal(a[key], b[key])
            assert not np.array_equal(a["fhF"], b["fhF"])
    runs = dst/"runs"
    res = {}
    for arm in ("nee", "mis"):
        job = runs/f"{arm}_10202"
        if job.exists():
            shutil.rmtree(job)
        res[arm] = T7.trainer(dst/arm, job, 10202, 40)
    assert res["nee"]["init_sha256"] == res["mis"]["init_sha256"]
    order = {arm: [r["item"] for r in T7.steps(runs/f"{arm}_10202"/"steps.jsonl")] for arm in ("nee", "mis")}
    assert order["nee"] == order["mis"]
    ev = FROZEN.parent/"ecro_learn118d"/"eval118d.py"
    outs = []
    for i in range(2):
        p = runs/f"eval_{i}.json"
        p.unlink(missing_ok=True)
        subprocess.run([sys.executable, "-B", str(ev), str(dst/"validation"), str(p), f"final={runs/'mis_10202'}"], check=True)
        outs.append(json.loads(p.read_text())["final"])
    assert outs[0] == outs[1]
    out.update(validation_items_equal_ladder=True, paired=True, init_and_order_equal=True, evaluation_reproducible=True,
               train={a: dict(per_step=r["seconds"]/r["last_step"], peak_mib=r["peak_mib"]) for a, r in res.items()})
    report(dev/f"test_mini_{kind}.json", out)


def render(dev, prior, kind):
    dev_ladder()
    import render127 as R
    import render127a as RA
    R.RES, R.PANELS, R.REF_SPP, R.FRAME_SPP, R.FINAL_STEP = (64, 36), (16,), 16, 16, 40
    R.FULL, R.BMW_VIEWS, R.SEED_OFFSET = "probe", (0,), DEV_OFFSET
    tick = time.perf_counter()
    RA.main(dev, kind)
    lad = json.loads((dev/kind/"ladder.json").read_text())
    tier = max(lad["final_tier"][str(p)] for p in (12, 13, 14, 15))
    import ladder127a as L
    rec = L.load(dev/kind/"probe"/"held"/"panel_16"/"oracle0.npz")
    assert int(rec["spp"]) == tier == R.TABLE_SPP
    rows = json.loads((dev/kind/"probe"/"held"/"panel_16"/"metrics0.json").read_text())
    for v in rows.values():
        assert np.isfinite(v["single_l1_to_oracle"]) and all(np.isfinite(x) for x in v["high_learned_vs_native"].values())
    report(dev/f"test_render_{kind}.json", dict(seconds=time.perf_counter()-tick, oracle_spp=tier, jobs=sorted(rows)))


def decision(dev, prior, manifest):
    import experiment127a as X
    root = dev/"decision"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    auth = X.authenticate(root, prior, manifest)
    assert len(auth["frozen_code"]) == 11 and auth["verdict"]["outcome"] == "TRAINING_INELIGIBLE"
    cases = {"all": ({}, "HOLD_BEFORE_TRAINING"),
             "bmw_predictor": ({"bmw": ("PRECISION_UNRESOLVED", "VALIDATION_QUALIFIED")}, "PRECISION_UNRESOLVED"),
             "lr3_validation": ({"lr3": ("PREDICTOR_QUALIFIED", "VALIDATION_PRECISION_UNRESOLVED")}, "VALIDATION_PRECISION_UNRESOLVED")}
    out = dict(authenticated_evidence=len(auth["evidence"]))
    for name, (over, expect) in cases.items():
        r = dev/f"decision_{name}"
        if r.exists():
            shutil.rmtree(r)
        for kind in ("bmw", "lr3"):
            (r/kind).mkdir(parents=True)
            pred, val = over.get(kind, ("PREDICTOR_QUALIFIED", "VALIDATION_QUALIFIED"))
            (r/kind/"ladder.json").write_text(json.dumps(dict(predictor=pred, validation=val, final_tier={})))
            (r/kind/"own.json").write_text(json.dumps(dict(label="resolved")))
        got = X.phase_a(r, prior, manifest, 1)
        assert got == expect, (name, got)
        out[name] = got
    report(dev/"test_decision.json", out)


def throughput(dev, *_):
    import dataset127 as D
    import ladder127a as L
    L.SEED_OFFSET = DEV_OFFSET
    xml = str(dev/"bmw"/"scene.xml")
    folder = dev/"bmw"/"throughput"
    folder.mkdir(exist_ok=True)
    jobs = [("bank", str(folder/f"c{c}.npz"), 12, 512, L.chunk_seed("bmw", 12, 0, c), "mis") for c in (1, 2, 3)]
    tick = time.perf_counter()
    D.produce(xml, jobs, 3)
    wall = time.perf_counter()-tick
    per = [float(L.load(Path(j[1]))["seconds"]) for j in jobs]
    report(dev/"test_throughput.json", dict(workers=3, chunks=3, wall_seconds=wall, bank_seconds=per))
    print("THROUGHPUT", wall, per)


def othergpu(dev, *_):
    """Run on the other host GPU after `throughput`: regenerate the same three dev chunks with 2 workers and compare."""
    import os
    import dataset127 as D
    import ladder127a as L
    L.SEED_OFFSET = DEV_OFFSET
    host = os.environ.get("WL127A_HOST_GPU", "x")
    xml = str(dev/"bmw"/"scene.xml")
    ref, folder = dev/"bmw"/"throughput", dev/"bmw"/f"throughput_gpu{host}"
    folder.mkdir(exist_ok=True)
    jobs = [("bank", str(folder/f"c{c}.npz"), 12, 512, L.chunk_seed("bmw", 12, 0, c), "mis") for c in (1, 2, 3)]
    tick = time.perf_counter()
    D.produce(xml, jobs, 2)
    wall = time.perf_counter()-tick
    out = dict(host_gpu=host, name=os.environ.get("WL127A_GPU_NAME"), workers=2, chunks=3, wall_seconds=wall, arrays={})
    for c in (1, 2, 3):
        a, b = L.load(folder/f"c{c}.npz"), L.load(ref/f"c{c}.npz")
        out["bank_seconds_" + str(c)] = float(a["seconds"])
        for k in sorted(b):
            x, y = np.asarray(a[k]), np.asarray(b[k])
            if k == "seconds" or x.ndim == 0 and x.dtype.kind == "f":
                continue
            if x.dtype.kind in "iub" or x.ndim == 0:
                assert np.array_equal(x, y), (c, k)
                continue
            r = float(np.abs(x.astype(np.float64)-y).sum()/max(np.abs(y.astype(np.float64)).sum(), 1e-300))
            out["arrays"][f"c{c}.{k}"] = r
            assert r <= 1e-4, (c, k, r)
    report(dev/f"test_othergpu_{host}.json", out)
    print("OTHERGPU", wall, max(out["arrays"].values()))


if __name__ == "__main__":
    mode, dev = sys.argv[1], Path(sys.argv[2])
    dev.mkdir(parents=True, exist_ok=True)
    args = [x if x in ("bmw", "lr3") else Path(x) for x in sys.argv[3:]]
    {"seeds": seeds, "pool": pool, "ladder": ladder, "own": own, "mini": mini, "render": render, "decision": decision,
     "throughput": throughput, "othergpu": othergpu}[mode](dev, *args)
    print("TEST_OK", mode, *sys.argv[3:], flush=True)
