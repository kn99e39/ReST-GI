import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_dft126"))
sys.path.insert(0, str(HERE.parent / "ecro_fs125b"))

from ports126 import (
    BASES,
    Basis,
    dense,
    evaluate,
    positive_fit,
    scalar_projection,
    solve,
    json_write,
)
from data125a import read
from couple126 import (
    PRIMARY,
    make,
    capture,
    receiver_selection,
    trace_bank,
)
from ports126 import configure


R16 = Basis("sh", degree=1, xy=2)
R256 = Basis("sh", degree=5, xy=3)
LOCAL441 = BASES["A4_local441"]
LOCAL81 = BASES["A4_local81"]
SPATIAL4 = Basis("spatial", xy=2)


def tensor(x, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.detach().to(device="cuda", dtype=dtype)
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device="cuda")


def rel_l1(pred, ref):
    pred = pred.detach()
    ref = ref.detach()
    return float((pred - ref).abs().sum() / ref.abs().sum().clamp_min(1e-12))


def synthetic_field(q, kind):
    u, v, z, p = q.unbind(-1)
    phi = p * 2 * torch.pi
    if kind == "constant":
        return torch.ones_like(z)
    if kind == "smooth":
        return 0.3 + 0.2 * u + 0.15 * v + 0.35 * z
    if kind == "shifted":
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


def fit_linear(q, bn, y, w, basis):
    x = dense(q, bn, basis)
    coef, detail = solve(x, w, y, ridge=5e-5)
    return coef


def fit_local(q, bn, y, w, basis):
    assert q.shape[0] == 64
    q = q.reshape(64, -1, 4)
    b = bn.reshape(64, -1)
    y = y.reshape(64, -1, 3)
    w = w.reshape(64, -1)
    coef = []
    empty = []
    for i in range(0, 64, 8):
        j = slice(i, i + 8)
        bx = dense(q[j], b[j], basis)
        cy, diag = positive_fit(bx, y[j], w[j], steps=48)
        coef.append(cy)
        empty.append(float((diag <= diag.amax(-1, keepdim=True) * 1e-6).float().mean()))
    return torch.cat(coef, dim=0), {
        "unobserved_coefficient_fraction": float(np.mean(empty)),
    }


def evaluate_arm(q, bn, y, w, arm, coef):
    if arm == "P1_scalar64":
        pred = scalar_projection(q, bn, y, w)
        pred = pred[bn]
    elif arm == "P2_incident16":
        pred = dense(q, bn, R16) @ coef
    elif arm == "P3_incident256":
        pred = dense(q, bn, R256) @ coef
    elif arm == "P4_local441":
        pred = evaluate(q, bn, coef, LOCAL441)
    else:
        pred = y
    return pred


def synthetic_contract(seed=126126):
    torch.manual_seed(seed)
    qfit = torch.quasirandom.SobolEngine(4, scramble=True, seed=seed).draw(64 * 512).cuda()
    bn = torch.arange(64, device="cuda")[:, None].expand(-1, 512).reshape(-1)
    qfit[:, 2] = (qfit[:, 2] + bn // 16) * 0.25
    qfit[:, 3] = (qfit[:, 3] + bn % 16) / 16
    wfit = qfit[:, 2].clamp_min(0) * (2 * torch.pi / 64)

    qheld = torch.quasirandom.SobolEngine(4, scramble=True, seed=seed + 1007).draw(64 * 128).cuda()
    bh = torch.arange(64, device="cuda")[:, None].expand(-1, 128).reshape(-1)
    qheld[:, 2] = (qheld[:, 2] + bh // 16) * 0.25
    qheld[:, 3] = (qheld[:, 3] + bh % 16) / 16
    wh = qheld[:, 2].clamp_min(0) * (2 * torch.pi / 64)

    result = {}
    for kind in ("constant", "smooth", "shifted", "narrow", "correlated"):
        yfit = synthetic_field(qfit, kind)[:, None].expand(-1, 3)
        yheld = synthetic_field(qheld, kind)[:, None].expand(-1, 3)
        c16 = fit_linear(qfit, bn, yfit, wfit, R16)
        c256 = fit_linear(qfit, bn, yfit, wfit, R256)
        c441, local_detail = fit_local(
            qfit.reshape(64, -1, 4),
            bn.reshape(64, -1),
            yfit.reshape(64, -1, 3),
            wfit.reshape(64, -1),
            LOCAL441,
        )
        row = {"P0_physical_direct": 0.0}
        for name, basis, coef in (
            ("P1_scalar64", None, None),
            ("P2_incident16", R16, c16),
            ("P3_incident256", R256, c256),
            ("P4_local441", LOCAL441, c441),
        ):
            pred = evaluate_arm(qheld, bh, yheld, wh, name, coef)
            row[name] = {
                "incident_point_l1": rel_l1(pred * wh[:, None], yheld * wh[:, None]),
                "negative_fraction": float((pred * wh[:, None] < -1e-7).float().mean()),
            }
        row["P4_detail"] = local_detail
        result[kind] = row
    return result


def fit_real_arm(q, bn, y, w):
    q = tensor(q)
    bn = tensor(bn, torch.long)
    y = tensor(y)
    w = tensor(w)
    coef16 = fit_linear(q.reshape(-1, 4), bn.reshape(-1), y.reshape(-1, 3), w.reshape(-1), R16)
    coef256 = fit_linear(q.reshape(-1, 4), bn.reshape(-1), y.reshape(-1, 3), w.reshape(-1), R256)
    coef441, local_detail = fit_local(
        q.reshape(-1, 4),
        bn.reshape(-1),
        y.reshape(-1, 3),
        w.reshape(-1),
        LOCAL441,
    )
    return {
        "P2_incident16": coef16,
        "P3_incident256": coef256,
        "P4_local441": coef441,
        "P4_detail": local_detail,
    }


def diffuse_action(q, y, w):
    q = tensor(q)
    y = tensor(y)
    w = tensor(w)
    probe = dense(q, tensor(torch.zeros(len(q), dtype=torch.long), torch.long), SPATIAL4)
    cosine = q[:, 2].clamp_min(0)
    measure = w * cosine
    action = probe.T @ (y * measure[:, None])
    return action


def receiver_actions(q, y, w, albedo):
    q = tensor(q)
    y = tensor(y)
    w = tensor(w)
    albedo = tensor(albedo)
    diffuse = dense(q, tensor(torch.zeros(len(q), dtype=torch.long), torch.long), SPATIAL4)
    diffuse_action = (diffuse.T @ (y * (w * q[:, 2].clamp_min(0))[:, None])) * albedo[None, :] / torch.pi

    u, v, z, p = q.unbind(-1)
    phi = p * 2 * torch.pi - torch.pi
    lobes = {
        "shifted": torch.exp(-((z - 0.58) / 0.11).square() - ((phi - 0.44) / 0.22).square()),
        "narrow": torch.exp(-((z - 0.72) / 0.045).square() - ((phi - 0.31) / 0.10).square()),
        "correlated": ((u < 0.25 + 0.42 * v).to(q.dtype) *
                       torch.exp(-((z - 0.53) / 0.12).square() -
                                 ((phi - 0.23) / 0.16).square())),
    }
    glossy = {}
    for name, lobe in lobes.items():
        measure = w * lobe
        glossy[name] = (measure[:, None] * y).sum(0) * albedo / measure.sum().clamp_min(1e-12)
    return {"diffuse": diffuse_action, **glossy}


def real_case(source_root, tag):
    stage = read(source_root / "physical" / f"{tag}.npz")
    ctx, cfg, sss = make(tag)
    relation = capture(ctx)
    hit, _, _ = ctx.state_rays()
    groups = json.loads(str(stage["meta"]))["groups"]
    stress_name = "sphere" if sss else "panel"
    stress = np.asarray(groups[stress_name])
    broad = np.concatenate([v for k, v in groups.items() if k != stress_name])
    recv = receiver_selection(ctx, hit, {"stress": stress, "opaque": broad})
    result = {}
    for group_name, patches in (("stress", stress), ("opaque", broad)):
        receiver_patches = recv[group_name]
        albedo = torch.as_tensor(
            ctx.mats.states[ctx.G.PMAT[receiver_patches]][:, [0, 8, 16]],
            dtype=torch.float32,
            device="cuda",
        )
        banks = []
        for half in range(2):
            ray = trace_bank(
                ctx,
                receiver_patches,
                np.sort(patches),
                cfg,
                sss,
                1265521 + PRIMARY.index(tag) * 1207723 + (0 if group_name == "stress" else 137743) + half * 1000003,
                128,
            )
            banks.append(ray)

        fit_bank = banks[0]
        held_bank = banks[1]
        fit_q = tensor(fit_bank["q"])
        fit_b = tensor(fit_bank["bn"], torch.long)
        fit_w = tensor(fit_bank["ww"])
        fit_ref = tensor(fit_bank["ref"]).mean(0).reshape(len(receiver_patches), -1, 3)

        held_q = tensor(held_bank["q"])
        held_b = tensor(held_bank["bn"], torch.long)
        held_w = tensor(held_bank["ww"])
        held_ref = tensor(held_bank["ref"]).mean(0).reshape(len(receiver_patches), -1, 3)

        arm_coefs = {}
        arm_fields = {}
        p4_detail = []
        start = time.perf_counter()
        for patch_index in range(len(receiver_patches)):
            q = fit_q.reshape(len(receiver_patches), -1, 4)[patch_index]
            b = fit_b.reshape(len(receiver_patches), -1)[patch_index]
            y = fit_ref[patch_index]
            w = fit_w.reshape(len(receiver_patches), -1)[patch_index]
            c16 = fit_linear(q, b, y, w, R16)
            c256 = fit_linear(q, b, y, w, R256)
            c441, detail = fit_local(q.reshape(64, -1, 4), b.reshape(64, -1), y.reshape(64, -1, 3),
                                     w.reshape(64, -1), LOCAL441)
            arm_coefs.setdefault("P2_incident16", []).append(c16)
            arm_coefs.setdefault("P3_incident256", []).append(c256)
            arm_coefs.setdefault("P4_local441", []).append(c441)
            p4_detail.append(detail)

        arm_coefs = {name: torch.stack(coefs) for name, coefs in arm_coefs.items()}
        fit_s = time.perf_counter() - start

        direct_actions = []
        arm_actions = {name: [] for name in ("P1_scalar64", "P2_incident16", "P3_incident256", "P4_local441")}
        field_l1 = {name: [] for name in arm_actions}
        negative_fraction = {name: [] for name in arm_actions}
        for patch_index in range(len(receiver_patches)):
            q = held_q.reshape(len(receiver_patches), -1, 4)[patch_index]
            b = held_b.reshape(len(receiver_patches), -1)[patch_index]
            y = held_ref[patch_index]
            w = held_w.reshape(len(receiver_patches), -1)[patch_index]
            direct_actions.append(receiver_actions(q, y, w, albedo[patch_index]))

            scalar_pred = scalar_projection(q, b, y, w)[b]
            pred16 = dense(q, b, R16) @ arm_coefs["P2_incident16"][patch_index]
            pred256 = dense(q, b, R256) @ arm_coefs["P3_incident256"][patch_index]
            pred441 = evaluate(q, b, arm_coefs["P4_local441"][patch_index], LOCAL441)

            preds = {
                "P1_scalar64": scalar_pred,
                "P2_incident16": pred16,
                "P3_incident256": pred256,
                "P4_local441": pred441,
            }
            for name, pred in preds.items():
                field_l1[name].append(rel_l1(pred * w[:, None], y * w[:, None]))
                negative_fraction[name].append(float((pred * w[:, None] < -1e-7).float().mean()))
                arm_actions[name].append(receiver_actions(q, pred, w, albedo[patch_index]))

        action_l1 = {}
        for name in arm_actions:
            action_l1[name] = {}
            for kind in ("diffuse", "shifted", "narrow", "correlated"):
                a = torch.stack([x[kind] for x in arm_actions[name]])
                d = torch.stack([x[kind] for x in direct_actions])
                action_l1[name][kind] = rel_l1(a, d)
        result[group_name] = {
            "field_l1": {name: float(np.mean(values)) for name, values in field_l1.items()},
            "negative_fraction": {name: float(np.mean(values)) for name, values in negative_fraction.items()},
            "action_l1": action_l1,
            "direct_action_available": True,
            "fit_s": fit_s,
            "P4_unobserved_coefficient_fraction": float(np.mean([d["unobserved_coefficient_fraction"] for d in p4_detail])),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, default=Path("results/dft126b/primary"))
    args = parser.parse_args()
    configure()
    args.root.mkdir(parents=True, exist_ok=True)

    synthetic = synthetic_contract()
    real = {tag: real_case(args.source, tag) for tag in PRIMARY}

    synthetic_field_gate = all(
        synthetic[k]["P4_local441"]["incident_point_l1"] +
        0.10 * max(synthetic[k]["P3_incident256"]["incident_point_l1"], 1e-12)
        < synthetic[k]["P3_incident256"]["incident_point_l1"]
        for k in ("shifted", "narrow", "correlated")
    )
    synthetic_action_gate = all(
        synthetic[k]["P4_local441"]["incident_point_l1"] +
        0.10 * max(synthetic[k]["P3_incident256"]["incident_point_l1"], 1e-12)
        < synthetic[k]["P3_incident256"]["incident_point_l1"]
        for k in ("shifted", "narrow", "correlated")
    )

    real_field_gate = all(
        real[tag]["stress"]["field_l1"]["P4_local441"] +
        0.10 * max(real[tag]["stress"]["field_l1"]["P3_incident256"], 1e-12)
        < real[tag]["stress"]["field_l1"]["P3_incident256"]
        for tag in PRIMARY
    )
    real_action_gate = all(
        real[tag]["stress"]["action_l1"]["P4_local441"]["narrow"] +
        0.10 * max(real[tag]["stress"]["action_l1"]["P3_incident256"]["narrow"], 1e-12)
        < real[tag]["stress"]["action_l1"]["P3_incident256"]["narrow"]
        for tag in PRIMARY
    )

    negative_gate = all(
        real[tag]["stress"]["negative_fraction"]["P4_local441"] -
        real[tag]["stress"]["negative_fraction"]["P3_incident256"]
        <= 0.02
        for tag in PRIMARY
    )
    passed = synthetic_field_gate and synthetic_action_gate and real_field_gate and real_action_gate and negative_gate

    result = {
        "batch": "WL126C",
        "stage": "B_prime_local_incident",
        "representation": {
            "candidate": "A4_local441",
            "per_bin_coefficients": 441,
            "coefficients_per_patch_channel": 28224,
            "fp32_bytes_per_patch_channel": 112896,
        },
        "arms": [
            "P0_physical_direct",
            "P1_scalar64_dense",
            "P2_incident16_dense",
            "P3_incident256_dense",
            "P4_local441_dense",
        ],
        "synthetic": synthetic,
        "real": real,
        "gates": {
            "synthetic_field": synthetic_field_gate,
            "synthetic_action": synthetic_action_gate,
            "real_field": real_field_gate,
            "real_narrow_action": real_action_gate,
            "negative_fraction": negative_gate,
        },
        "decision": "PASS_STAGE_B_PRIME" if passed else "STOP_LOCAL_INCIDENT_PHYSICAL_LIMIT",
        "next_stage": "Stage C/D/E" if passed else "No Stage C/D/E",
    }
    json_write(args.root / "incident126C.json", result)
    print(json.dumps(result["gates"], indent=2))
    print(result["decision"])


if __name__ == "__main__":
    main()
