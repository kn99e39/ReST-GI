"""WL127 focused tests on a development root (non-evidence seeds, reduced budgets except the full-scale units).

    python test127.py units  DEV_ROOT EVIDENCE_ROOT SCENE   full-scale 64 / 512-proposal whole-table banks (time, closure,
                                                          matched NEE / MIS accepted counts, decomposition, finiteness)
    python test127.py mini   DEV_ROOT EVIDENCE_ROOT SCENE   reduced dataset (2 train / 1 val items, spp / 16) through the
                                                          unchanged dataset127 code; arm pairing; trainer determinism
                                                          (init, item order) across arms; checkpoint resume equivalence;
                                                          evaluator reproducibility; trainer step time and peak memory
    python test127.py render DEV_ROOT EVIDENCE_ROOT SCENE   render127 on the mini run (small resolution / spp, one panel)

Dev seeds are the frozen seeds + DEV_OFFSET, so no development sample coincides with an evidence sample.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_OFFSET = 700_000_000


def fixture(dev, evidence, scene):
    """Copy the qualified fixture (scene.xml, scene.json, panel meshes) into the dev root; prepare() re-validates hashes."""
    src, dst = evidence/scene, dev/scene
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if (f.name in ("scene.xml", "scene.json") or f.suffix == ".ply") and not (dst/f.name).exists():
            shutil.copy2(f, dst/f.name)
    sys.path.insert(0, str(HERE))
    from scene127 import prepare
    return prepare(dst, scene)


def units(dev, evidence, scene):
    fixture(dev, evidence, scene)
    from area127 import T, targets
    from scene127 import lights, save
    lr = T.L3.LR3(str(dev/scene/"scene.xml"))
    em = lights(lr)
    out = dict(scene=scene, N=lr.N, slots=lr.N*T.P.NB)
    runs = {}
    for arm, spp in (("nee", 64), ("mis", 64), ("mis", 512)):
        tick = time.perf_counter()
        r = targets(lr, em[0], spp, 1278000000+DEV_OFFSET+spp, arm)
        sec = time.perf_counter()-tick
        runs[f"{arm}_{spp}"] = r
        out[f"{arm}_{spp}"] = dict(seconds=sec, closure=r["closure"], accepted=int(r["counts"].sum()),
                                   energy=float((r["f2"].astype(np.float64)+r["fhF"]).sum()),
                                   single=float(r["f2"].sum(dtype=np.float64)), global_=float(r["fhF"].sum(dtype=np.float64)),
                                   strategy_rgb=np.asarray(r["strategy_rgb"]).tolist(),
                                   finite=bool(np.isfinite(r["f2"]).all() and np.isfinite(r["fhF"]).all()))
        print("UNIT", scene, arm, spp, round(sec, 2), flush=True)
    # The paired 64-proposal NEE / MIS banks share the seed: identical accepted counts, same probe rays.
    np.testing.assert_array_equal(runs["nee_64"]["counts"], runs["mis_64"]["counts"])
    out["paired_counts_equal"] = True
    save(dev/f"test_units_{scene}.json", out)


def small(D):
    """Reduced-budget dataset127: 2 train / 1 val items, spp / 16, dev seeds (job tuples carry spp and seed to the workers)."""
    orig_conf = D.configurations

    def configurations(kind, split, count):
        return orig_conf(kind, split, count)[:2 if split == "train" else 1]
    D.configurations = configurations
    D.TRAIN_SPP, D.VAL_SPP, D.SEED_OFFSET = 4, 32, DEV_OFFSET


def trainer(data, out, seed, steps, resume=None, val="0:1"):
    args = [sys.executable, "-B", str(HERE/"train_resume127.py"), "--scene", "x", "--data", str(data), "--out", str(out),
            "--seed", str(seed), "--items", "all", "--kunit", "1", "--arm", "base", "--loss-arm", "own", "--steps", str(steps),
            "--stop-dead", "1000", "--ckpt-every", "20", "--val-every", "20", "--val-items", val, "--no-term-grads"]
    if resume:
        args += ["--resume", str(resume)]
    subprocess.run(args, check=True)
    return json.loads((out/"result.json").read_text())


def steps(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def mini(dev, evidence, scene):
    import torch
    fixture(dev, evidence, scene)
    sys.path.insert(0, str(HERE))
    import dataset127 as D
    from scene127 import save
    small(D)
    tick = time.perf_counter()
    dst = D.materialize(dev, scene)
    report = dict(scene=scene, dataset_seconds=time.perf_counter()-tick)
    meta = json.loads((dst/"dataset.json").read_text())
    for name in meta["train_hashes"]["nee"]:
        with np.load(dst/"nee"/"train"/name) as a, np.load(dst/"mis"/"train"/name) as b:
            for key in ("s", "counts", "emitters", "K_star"):
                np.testing.assert_array_equal(a[key], b[key])
            assert a["f2"].shape == b["f2"].shape == a["s"].shape and a["s"].shape[0] == 4
            assert a["f2"].dtype == np.float32 and a["s"].dtype == np.float32
            assert not np.array_equal(a["fhF"], b["fhF"])       # estimators differ on the same draws
    runs = dst/"runs"
    res = {}
    for arm in ("nee", "mis"):
        out = runs/f"{arm}_10202"
        if out.exists():
            shutil.rmtree(out)
        tick = time.perf_counter()
        res[arm] = trainer(dst/arm, out, 10202, 40)
        res[arm]["wall"] = time.perf_counter()-tick
    assert res["nee"]["init_sha256"] == res["mis"]["init_sha256"]
    order = {arm: [r["item"] for r in steps(runs/f"{arm}_10202"/"steps.jsonl")] for arm in ("nee", "mis")}
    assert order["nee"] == order["mis"] and len(order["nee"]) == 40
    report["init_and_order_equal"] = True
    # Resume: 20 steps, then resume to 40 from ckpt_00020; compare with the continuous mis run.
    part = runs/"mis_resume"
    if part.exists():
        shutil.rmtree(part)
    trainer(dst/"mis", part, 10202, 20)
    shutil.copy2(part/"ckpt_00020.pt", part/"resume_from.pt")
    r2 = trainer(dst/"mis", part, 10202, 40, resume=part/"resume_from.pt")
    a = torch.load(runs/"mis_10202"/"model.pt", map_location="cpu")
    b = torch.load(part/"model.pt", map_location="cpu")
    diff = max(float((a[k].double()-b[k].double()).abs().max()) for k in a)
    scale = max(float(a[k].double().abs().max()) for k in a)
    la, lb = steps(runs/"mis_10202"/"steps.jsonl"), steps(part/"steps.jsonl")
    assert [x["step"] for x in la] == [x["step"] for x in lb]
    loss_diff = max(abs(sum(x["losses"])-sum(y["losses"])) / max(abs(sum(x["losses"])), 1e-30) for x, y in zip(la, lb))
    report["resume"] = dict(max_abs_param_diff=diff, param_scale=scale, max_rel_loss_diff=loss_diff,
                            vhist_steps=[v["step"] for v in r2["val_history"]], status=r2["status"], last_step=r2["last_step"])
    assert r2["last_step"] == 40 and [v["step"] for v in r2["val_history"]] == [20, 40]
    assert diff <= 1e-4*max(scale, 1.) and loss_diff <= 1e-4, report["resume"]
    # Hard-kill resume: steps.jsonl ends in a record cut off mid-write; resume from ckpt_00020 must drop it.
    cut = runs/"mis_cut"
    if cut.exists():
        shutil.rmtree(cut)
    shutil.copytree(part, cut)
    for f in ("result.json", "model.pt"):
        (cut/f).unlink()
    text = (cut/"steps.jsonl").read_text()
    (cut/"steps.jsonl").write_text(text + text.splitlines()[-1][:57])
    r4 = trainer(dst/"mis", cut, 10202, 40, resume=cut/"ckpt_00020.pt")
    d4 = max(float((a[k].double()-torch.load(cut/"model.pt", map_location="cpu")[k].double()).abs().max()) for k in a)
    assert r4["last_step"] == 40 and d4 <= 1e-4*max(scale, 1.) and [x["step"] for x in steps(cut/"steps.jsonl")] == [x["step"] for x in la]
    # Resume from the final checkpoint (killed after ckpt_00040, before result.json): writes the result without a step.
    fin = runs/"mis_final"
    if fin.exists():
        shutil.rmtree(fin)
    shutil.copytree(runs/"mis_10202", fin)
    for f in ("result.json", "model.pt"):
        (fin/f).unlink()
    r3 = trainer(dst/"mis", fin, 10202, 40, resume=fin/"ckpt_00040.pt")
    d3 = max(float((a[k].double()-torch.load(fin/"model.pt", map_location="cpu")[k].double()).abs().max()) for k in a)
    assert r3["last_step"] == 40 and r3["status"] == "completed" and d3 == 0.0 and [v["step"] for v in r3["val_history"]] == [20, 40]
    report["resume_after_cut_log"] = dict(max_abs_param_diff=d4)
    report["resume_from_final_checkpoint"] = dict(max_abs_param_diff=d3)
    # Independent evaluation: twice, identical numbers.
    ev = HERE.parent/"ecro_learn118d"/"eval118d.py"
    outs = []
    for i in range(2):
        p = runs/f"eval_{i}.json"
        if p.exists():
            p.unlink()
        subprocess.run([sys.executable, "-B", str(ev), str(dst/"validation"), str(p), f"final={runs/'mis_10202'}"], check=True)
        outs.append(json.loads(p.read_text())["final"])
    for c in ("whole", "single", "global"):
        assert outs[0][c] == outs[1][c], c
    report["evaluation_reproducible"] = True
    report["train"] = {arm: dict(seconds=r["seconds"], peak_mib=r["peak_mib"], per_step=r["seconds"]/r["last_step"], N=r["N"],
                                 params=r["params"], k=r["k"]) for arm, r in res.items()}
    assert all(r["params"] == 735664 for r in res.values())
    save(dev/f"test_mini_{scene}.json", report)


def render(dev, evidence, scene):
    import render127 as R
    from scene127 import save
    # Small budgets; eligibility from the mini run (40 steps) via the module constants.
    R.RES, R.PANELS, R.REF_SPP, R.TABLE_SPP, R.FRAME_SPP, R.FINAL_STEP = (64, 36), (16,), 16, 8, 16, 40
    R.FULL, R.BMW_VIEWS, R.SEED_OFFSET = "probe", (0,), DEV_OFFSET
    tick = time.perf_counter()
    summary = R.run(dev, scene)
    rows = json.loads((dev/scene/"probe"/"held"/"panel_16"/"metrics0.json").read_text())
    assert rows and summary["jobs"]
    for v in rows.values():
        assert all(np.isfinite(x) for k in ("high_learned_vs_native", "high_native_vs_physical") for x in v[k].values())
        assert np.isfinite(v["single_l1_to_oracle"]) and v["table_bytes"] > 0
    # LOW is shared: frame9 events 1-2 do not read the table (oracle vs learned equal on e1 + e2 with common camera samples,
    # up to float32 accumulation order: 2e-7 absolute observed on LR3).
    with np.load(dev/scene/"probe"/"held"/"panel_16"/"frames_0.npz") as z:
        names = [k for k in z.files if k.startswith("learned_")]
        low = [float(np.abs(z[n][:2]-z["oracle"][:2]).max()/max(np.abs(z["oracle"][:2]).max(), 1e-30)) for n in names]
    assert max(low) <= 1e-5, low
    save(dev/f"test_render_{scene}.json", dict(seconds=time.perf_counter()-tick, rows=rows, low_max_rel_diff=max(low)))


def pilot(dev, evidence, scene):
    """pilot127 code paths at small budgets (dev seeds). The physical check's pass flag is overridden after it is computed
    so that the target-precision part also runs; nothing here is evidence."""
    fixture(dev, evidence, scene)
    import pilot127 as P
    from scene127 import save
    P.PHYS_SLOTS, P.PHYS_SPP, P.PHYS_REPLICAS = 256, 128, 3
    P.REPLICA_SPP, P.REF_SPP, P.PANELS, P.SEED_OFFSET = 4, 8, (0,), DEV_OFFSET
    original = P.physical

    def physical(lr, which):
        out = original(lr, which)
        out["dev_original_passed"] = out["passed"]
        out["passed"] = True
        return out
    P.physical = physical
    for f in ("pilot.json", "physical_integral.json"):
        (dev/scene/f).unlink(missing_ok=True)
    tick = time.perf_counter()
    res = P.pilot(dev, scene)
    row = res["panels"]["0"] if "0" in res["panels"] else res["panels"][0]
    for arm in ("nee", "mis"):
        m = row[arm]
        assert len(m["losses"]) == 4 and all(np.isfinite(x["own"]["common_gamma"]) for x in m["losses"])
        assert len(m["components"]["whole"]["replica_top_0p1pct_slot_share"]) == 4 and len(m["accounting"]) == 4
    assert row["mis"]["accounting"][0]["strategy_rgb_nee_hit"][1] > 0 and row["nee"]["accounting"][0]["strategy_rgb_nee_hit"][1] == 0
    assert set(res["integral"]["comparison"]) == {"native_mixture", "nee", "bsdf"}
    save(dev/f"test_pilot_{scene}.json", dict(seconds=time.perf_counter()-tick, result=res))


def gate(dev, evidence, scene):
    """experiment127.gate on synthetic runs with known outcomes (CPU only)."""
    import experiment127 as E
    root = dev/"gate_synth"
    if root.exists():
        shutil.rmtree(root)
    shape = (4, 2, 64, 3)
    field = np.ones(shape, np.float32)

    def build(case):
        for sc in E.SCENES:
            data = root/case/sc/"probe"
            for arm in E.ARMS:
                (data/arm/"train").mkdir(parents=True)
                for i, k in enumerate((1., 3.)):                    # average training field = 2 x the validation target
                    np.savez(data/arm/"train"/f"g{i:03d}.npz", f2=.5*k*field, fhF=.5*k*field)
            (data/"validation"/"val").mkdir(parents=True)
            np.savez(data/"validation"/"val"/"g000.npz", f2=.5*field, fhF=.5*field, f2b=.5*field, fhFb=.5*field)
        return root/case

    def make(case_root, sc, arm, seed, rel, ratio=1., status="completed", last=3000, h2000=None, h3000=None, losses=None):
        job = case_root/sc/"probe"/"runs"/f"{arm}_{seed}"
        job.mkdir(parents=True)
        hist = [dict(step=s, rel_l1_whole_single_global=[v, v, v]) for s, v in
                ((2000, rel+.05 if h2000 is None else h2000), (3000, rel if h3000 is None else h3000))]
        (job/"result.json").write_text(json.dumps(dict(status=status, last_step=last, init_sha256=f"i{seed}", item_files=["g000", "g001"],
                                                       seconds=1., peak_mib=1., val_history=hist)))
        (job/"independent.json").write_text(json.dumps(dict(final={c: dict(rel_l1=rel, pred_over_target=ratio) for c in
                                                                     ("whole", "single", "global")})))
        lines = [json.dumps(dict(step=s, losses=[(losses or (lambda s_: 1.))(s), 0., 0.])) for s in range(25, last+1, 25)]
        (job/"steps.jsonl").write_text("\n".join(lines)+"\n")

    def default(case, over=None):
        over = over or {}
        c = build(case)
        for sc in E.SCENES:
            for arm in E.ARMS:
                for seed in E.SEEDS:
                    kw = dict(rel=.5)
                    kw.update(over.get((sc, arm, seed), {}))
                    make(c, sc, arm, seed, **kw)
        return E.gate(c)
    out = {}
    out["all_pass"] = default("all_pass")
    assert out["all_pass"]["passed"] and abs(out["all_pass"]["results"]["bmw"]["mis"]["10202"]["average_field_l1"]-1.) < 1e-9
    out["bmw_progress"] = default("bmw_progress", {("bmw", "mis", 10203): dict(rel=.5, h2000=.51)})
    assert not out["bmw_progress"]["passed"]
    out["above_average"] = default("above_average", {("bmw", "mis", 10202): dict(rel=.94, h2000=1.2)})
    assert out["above_average"]["passed"]                                   # .94 < .95 and < 1.0 (average field)
    out["scale"] = default("scale", {("lr3", "mis", 10202): dict(rel=.5, ratio=2.5)})
    assert not out["scale"]["passed"]
    out["loss_window"] = default("loss_window", {("bmw", "mis", 10202): dict(rel=.5, losses=lambda s: 1. if s <= 2500 else 2.)})
    assert not out["loss_window"]["passed"]
    out["lr3_regression"] = default("lr3_regression", {("lr3", "nee", 10202): dict(rel=.3), ("lr3", "mis", 10202): dict(rel=.36)})
    assert not out["lr3_regression"]["passed"] and out["lr3_regression"]["lr3_nonreg_per_seed"]["10202"]["within_0p05"] is False
    out["lr3_a0_dead"] = default("lr3_a0_dead", {("lr3", "nee", 10202): dict(rel=.2, ratio=.01, status="STOP_DEAD_1000", last=1081)})
    assert out["lr3_a0_dead"]["passed"] and not out["lr3_a0_dead"]["lr3_nonreg_per_seed"]["10202"]["applicable"]
    out["nonfinite"] = default("nonfinite", {("bmw", "mis", 10202): dict(rel=float("nan"), ratio=float("nan"),
                                                                       status="STOP_NONFINITE_LOSS", last=1500)})
    assert not out["nonfinite"]["passed"]
    E.save(root/"nonfinite.json", out["nonfinite"])                       # NaN-safe write
    plan = E.full_runs(out["lr3_a0_dead"], "lr3")
    assert ("nee", 10202) not in plan and ("nee", 10203) in plan and len(plan) == 3
    # Per-job lock: a second holder is refused while the first is open.
    job = root/"lock"
    job.mkdir()
    fd = E.lock(job)
    try:
        E.lock(job)
        raise AssertionError("second lock acquired")
    except RuntimeError:
        pass
    import os
    os.close(fd)
    os.close(E.lock(job))
    # steps.jsonl trimming: a cut last line is dropped; a cut line elsewhere is an error.
    from train_resume127 import trimmed
    good = [json.dumps(dict(step=s)) for s in (1, 2, 3)]
    assert trimmed(good+['{"step": 4, "los'], 2) == good[:2]
    try:
        trimmed([good[0], '{"st', good[2]], 3)
        raise AssertionError("middle cut accepted")
    except AssertionError as e:
        assert "not the last" in str(e)
    E.save(dev/"test_gate.json", {k: dict(passed=v["passed"], lr3_nonreg=v["lr3_nonreg"]) for k, v in out.items()})


if __name__ == "__main__":
    mode, dev, evidence, scene = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    dev.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    {"units": units, "mini": mini, "render": render, "pilot": pilot, "gate": gate}[mode](dev, evidence, scene)
    print("TEST_OK", mode, scene, flush=True)
