"""WL131 Stage A authentication of the WL126 coupling stack on LabServer69 (Mitsuba 3.8 / Dr.Jit 1.3.1).

Re-runs coverage126.one (WL126 missing-key / within-key decomposition) through env131 and, instead of asserting equality to the
stored local-5080 (Mitsuba 3.5.1) references, records the cross-stack reproduction differences:
  - native ray hit/bin/endpoint agreement with the stored Stage A pinned labels;
  - dense physical action (D) and native action (N) vs the stored composition references (rtol 3e-6 in the frozen code);
  - the decomposition values vs results/dft126/primary/coverage_attribution.json.
python auth126_131.py OUT.json [TAG ...]
"""
import env131  # noqa: F401  (must be first)
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import coverage126 as CV
from couple126 import BANK, KA, make, native, trace_bank, receiver_tensors, moments, tensor, relative
from data125a import read

ROOT = Path(env131.REPO) / "results" / "dft126" / "primary"


def one(tag):
    t0 = time.time()
    stage = read(ROOT / "physical" / f"{tag}.npz")
    comparisons = json.loads((ROOT / f"stageB_{tag}.json").read_text())["stress"]
    reference = read(ROOT / "plots" / f"composition_{tag}_stress.npz")
    ctx, cfg, sss = make(tag)
    hit, _, _ = ctx.state_rays()
    group = json.loads(str(stage["meta"]))["groups"]
    patches = np.sort(group["sphere" if sss else "panel"])
    recv = np.array(comparisons["receiver_patches"])
    receiver_rgb = tensor(ctx.mats.states[ctx.G.PMAT[recv]][:, [0, 8, 16]], torch.float32)
    out = dict(tag=tag)
    try:
        native_ray = native(ctx, hit, patches, recv, stage)
        out["native_capture"] = "ok"
    except AssertionError as e:  # the frozen native() asserts the captured rays reproduce the stored pinned labels
        out["native_capture"] = f"assertion: {e}"
        return out
    have = CV.pair_codes(native_ray, patches, len(recv))
    have = np.unique(have[have >= 0])
    _, p, _, w = receiver_tensors(native_ray, len(recv), KA)
    native_action = moments(tensor(native_ray["ref"]).mean(0).reshape(len(recv), -1, 3), p, w) * receiver_rgb[:, None, :] / math.pi
    total = 0
    observed = 0
    banks = comparisons["dense_geometry_banks"]
    for bank in banks:
        ray = trace_bank(ctx, recv, patches, cfg, sss, bank["seed"], 128)
        mask = tensor(np.isin(CV.pair_codes(ray, patches, len(recv)), have)).reshape(len(recv), -1, 1)
        _, p, _, w = receiver_tensors(ray, len(recv), BANK)
        value = tensor(ray["ref"]).mean(0).reshape(len(recv), -1, 3)
        scale = receiver_rgb[:, None, :] / (math.pi * len(banks))
        total = total + moments(value, p, w) * scale
        observed = observed + moments(value * mask, p, w) * scale
    ref_D = torch.as_tensor(reference["ref"], device=total.device, dtype=total.dtype)
    ref_N = torch.as_tensor(reference["B1"], device=total.device, dtype=total.dtype)
    out["dense_action_rel_l1_vs_stored"] = relative(total, ref_D)
    out["dense_action_max_abs_vs_stored"] = float((total - ref_D).abs().max())
    out["native_action_rel_l1_vs_stored"] = relative(native_action, ref_N)
    out["native_action_max_abs_vs_stored"] = float((native_action - ref_N).abs().max())
    missed = total - observed
    residual = native_action - observed
    final = native_action - total
    out["identity_max"] = float((residual - missed - final).abs().max())
    s = total.sum().clamp_min(1e-20)
    out["missing_action_share"] = float(missed.sum() / s)
    out["observed_key_quadrature_l1_over_total"] = float(residual.abs().sum() / s)
    out["actual_native_l1"] = relative(native_action, total)
    out["banks"] = len(banks)
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    env131.configure()
    tags = sys.argv[2:] or list(CV.PRIMARY)
    stored = json.loads((ROOT / "coverage_attribution.json").read_text())
    res = dict(env=env131.device(), stored=stored, cases={})
    for tag in tags:
        res["cases"][tag] = one(tag)
        print(json.dumps(res["cases"][tag]), flush=True)
        Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
