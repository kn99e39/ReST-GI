import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_dft126"))

from ports126 import Basis, configure, dense, json_write
from data125a import read
from couple126 import (
    PRIMARY,
    trace_bank,
    receiver_selection,
    make,
    capture,
    tensor,
)


R16 = Basis("sh", degree=1, xy=2)
R256 = Basis("sh", degree=3, xy=4)


def rel_l1(pred, ref):
    pred = pred.detach()
    ref = ref.detach()
    return float((pred - ref).abs().sum() / ref.abs().sum().clamp_min(1e-12))


def synthetic_field(q, kind):
    u, v, z, p = q.unbind(-1)
    phi = p * 2 * torch.pi
    if kind == "smooth":
        return 0.3 + 0.2 * u + 0.15 * v + 0.35 * z
    if kind == "smooth_shifted":
        cz = 0.58 + 0.18 * (u - 0.5)
        cp = 0.44 + 0.12 * (v - 0.5)
        dp = (phi / (2 * torch.pi) - cp + 0.5).remainder(1) - 0.5
        return 0.015 + 1.2 * torch.exp(-((z - cz) / 0.11).square() - (dp / 0.025).square())
    if kind == "narrow":
        cz = 0.72 + 0.08 * u
        cp = 0.31 + 0.16 * v
        dp = (phi / (2 * torch.pi) - cp + 0.5).remainder(1) - 0.5
        return torch.exp(-((z - cz) / 0.045).square() - (dp / 0.012).square())
    if kind == "correlated":
        edge = (u < 0.25 + 0.42 * v).to(q.dtype)
        return (0.14 + 0.72 * edge) * torch.exp(
            -((z - (0.53 + 0.18 * v)) / 0.12).square()
            -((phi / (2 * torch.pi) - (0.23 + 0.14 * u)).remainder(1).sub(0.5).square() / 0.02)
        )
    raise KeyError(kind)


def synthetic_qualification(seed=126126):
    torch.manual_seed(seed)
    train = torch.rand(32768, 4)
    held = torch.rand(8192, 4)
    train[:, 2] = train[:, 2].clamp(-1, 1)
    held[:, 2] = held[:, 2].clamp(-1, 1)
    weight = train[:, 2].clamp_min(0) * 2 * torch.pi / 64
    held_weight = held[:, 2].clamp_min(0) * 2 * torch.pi / 64
    bn = torch.full((len(train),), 0, dtype=torch.long)
    held_bn = torch.full((len(held),), 0, dtype=torch.long)

    base = dense(train, bn, R16)
    rich = dense(train, bn, R256)
    held_base = dense(held, held_bn, R16)
    held_rich = dense(held, held_bn, R256)

    result = {}
    for kind in ("smooth", "smooth_shifted", "narrow", "correlated"):
        truth = synthetic_field(train, kind)[:, None]
        held_truth = synthetic_field(held, kind)[:, None]
        result[kind] = {}
        for name, x, hx in (
            ("incident16", base, held_base),
            ("incident256", rich, held_rich),
        ):
            xw = x * weight.sqrt()[:, None]
            yw = truth * weight.sqrt()[:, None]
            gram = xw.T @ xw
            rhs = xw.T @ yw
            coef = torch.linalg.solve(
                gram + 1e-5 * torch.eye(gram.shape[-1], dtype=gram.dtype),
                rhs,
            )
            pred = hx @ coef
            result[kind][name] = {
                "incident_point_l1": rel_l1(pred * held_weight[:, None], held_truth * held_weight[:, None]),
                "negative_fraction": float((pred < -1e-7).float().mean()),
            }
    return result


def real_basis_case(root, tag):
    stage = read(root / "physical" / f"{tag}.npz")
    ctx, cfg, sss = make(tag)
    relation = capture(ctx)
    hit, _, _ = ctx.state_rays()
    groups = json.loads(str(stage["meta"]))["groups"]
    stress = np.asarray(groups["sphere" if sss else "panel"])
    broad = np.concatenate([v for k, v in groups.items() if k not in ("sphere" if sss else "panel",)])
    receiving = receiver_selection(ctx, hit, {"stress": stress, "opaque": broad})

    result = {}
    for group_name, patches, receiver_patches in (
        ("stress", stress, receiving["stress"]),
        ("opaque", broad, receiving["opaque"]),
    ):
        arm = {}
        for basis_name, basis in (("incident16", R16), ("incident256", R256)):
            work = []
            for half in range(2):
                ray = trace_bank(
                    ctx,
                    receiver_patches,
                    np.sort(patches),
                    cfg,
                    sss,
                    1265521
                    + PRIMARY.index(tag) * 1207723
                    + (0 if group_name == "stress" else 137743)
                    + half * 1000003,
                    128,
                )
                q = tensor(ray["q"])
                bn = tensor(ray["bn"], torch.long)
                w = tensor(ray["ww"])
                truth = tensor(ray["ref"]).mean(0).reshape(len(receiver_patches), -1, 3)

                h = dense(q, bn, basis).reshape(len(receiver_patches), -1, basis.size)
                w = w.reshape(len(receiver_patches), -1)
                h = h * w.sqrt()[..., None]
                gram = h.transpose(-1, -2) @ h
                moment = h.transpose(-1, -2) @ (truth * w.sqrt()[..., None])
                coef = torch.linalg.solve(
                    gram + 1e-5 * torch.eye(
                        gram.shape[-1],
                        dtype=gram.dtype,
                        device=gram.device,
                    )[None],
                    moment,
                )
                hraw = h / w.sqrt()[..., None]
                projected = hraw @ coef
                work.append((projected, truth, w))

            pred0, truth0, weight0 = work[0]
            pred1, truth1, weight1 = work[1]
            pred = (pred0 + pred1) / 2
            truth = (truth0 + truth1) / 2
            weight = (weight0 + weight1) / 2
            arm[basis_name] = {
                "incident_point_l1": rel_l1(pred * weight[..., None], truth * weight[..., None]),
                "negative_fraction": float((pred * weight[..., None] < -1e-7).float().mean()),
                "weighted_bias": float(((pred - truth) * weight[..., None]).sum() / truth.abs().sum().clamp_min(1e-12)),
            }

        result[group_name] = arm
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    configure()

    synthetic = synthetic_qualification()
    real = {tag: real_basis_case(args.root, tag) for tag in PRIMARY}

    real_point = {
        tag: {
            group: {
                arm: row["incident_point_l1"]
                for arm, row in arms.items()
            }
            for group, arms in groups.items()
        }
        for tag, groups in real.items()
    }

    directional_gain = all(
        synthetic[k]["incident256"]["incident_point_l1"] +
        0.05
        < synthetic[k]["incident16"]["incident_point_l1"]
        for k in ("smooth_shifted", "narrow", "correlated")
    )
    real_gain = all(
        real_point[tag]["stress"]["incident256"] +
        0.10 * max(real_point[tag]["stress"]["incident16"], 1e-12)
        < real_point[tag]["stress"]["incident16"]
        for tag in PRIMARY
    )

    passed = bool(directional_gain and real_gain)
    result = {
        "batch": "WL126B",
        "stage": "B_prime_new_functional_incident",
        "representation": {
            "kind": "patch-wide spatial x real SH",
            "candidate": "4x4 spatial hats x degree-3 real SH",
            "coefficients_per_patch_channel": R256.size,
            "historical_comparison": "2x2 spatial hats x degree-1 real SH",
            "historical_comparison_coefficients": R16.size,
        },
        "synthetic": synthetic,
        "real_dev_replay": real,
        "real_stress_point_l1": real_point,
        "directional_gain": directional_gain,
        "real_gain": real_gain,
        "decision": "PASS_STAGE_B_PRIME" if passed else "STOP_NEW_INCIDENT_PHYSICAL_LIMIT",
        "next_stage": "Stage C" if passed else "No Stage C/D/E",
    }
    args.root.mkdir(parents=True, exist_ok=True)
    json_write(args.root / "incident126B.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
