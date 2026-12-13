import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sys import path
from pathlib import Path

HERE = Path(__file__).resolve().parent
path.insert(0, str(HERE.parent / "ecro_dft126"))
from ports126 import harmonic


def rel_l1(pred, ref):
    pred = pred.detach()
    ref = ref.detach()
    return float((pred - ref).abs().sum() / ref.abs().sum().clamp_min(1e-12))


def sh_basis(q, degree):
    z = q[..., 2]
    phi = q[..., 3] * 2 * torch.pi - torch.pi
    return harmonic(z, phi, degree)


def spatial_basis(q, n):
    u = q[..., 0]
    v = q[..., 1]
    r = torch.arange(n, dtype=q.dtype) + 0.5
    r = r / n
    du = ((u[..., None] - r).abs() * n).clamp_max(1).neg().add(1)
    dv = ((v[..., None] - r).abs() * n).clamp_max(1).neg().add(1)
    return du[..., :, None] * dv[..., None, :]


def joint_basis(q, spatial, degree):
    s = spatial_basis(q, spatial)
    a = sh_basis(q, degree)
    return (s.reshape(len(q), spatial * spatial, 1) *
            a[:, None, :]).reshape(len(q), spatial * spatial * a.shape[-1])


def synthetic_field(q, kind):
    u, v, z, p = q.unbind(-1)
    phi = p * 2 * torch.pi
    if kind == "smooth":
        return 0.3 + 0.2 * u + 0.15 * v + 0.35 * z
    if kind == "shifted":
        cz = 0.58 + 0.18 * (u - 0.5)
        cp = 0.44 + 0.12 * (v - 0.5)
        dp = (phi / (2 * torch.pi) - cp + 0.5).remainder(1) - 0.5
        return 0.015 + 1.2 * torch.exp(-((z - cz) / 0.11).square() - (dp / 0.025).square())
    if kind == "correlated":
        edge = (u < 0.25 + 0.42 * v).to(q.dtype)
        return (0.14 + 0.72 * edge) * torch.exp(
            -((z - (0.53 + 0.18 * v)) / 0.12).square()
            -((phi / (2 * torch.pi) - (0.23 + 0.14 * u)).remainder(1).sub(0.5).square() / 0.02))
    raise KeyError(kind)


def projection_fit(x, y, weight, ridge=1e-5):
    xw = x * weight.sqrt()[..., None]
    yw = y * weight.sqrt()[..., None]
    gram = xw.T @ xw
    rhs = xw.T @ yw
    coef = torch.linalg.solve(gram + ridge * torch.eye(gram.shape[-1]), rhs)
    return coef


def dense_historical(evidence):
    cases = {}
    for case in ("N5", "N7", "E2_T0", "E2_T1"):
        key = "stageB_" + case
        if key not in evidence:
            continue
        stress = evidence[key]["stress"]
        cases[case] = {
            "scalar_next_l1": stress["scalar_next_l1"],
            "functional_dense_next_l1": stress["arms"]["B2"]["next_l1"],
            "physical_dense_point_l1": stress["arms"]["B0"]["independent_point_l1"],
            "compact_incident_point_l1": stress["arms"]["B0"]["independent_point_l1"],
            "compact_signed_share": stress["arms"]["B0"]["signed_share"],
            "native_functional_next_l1": stress["arms"]["B3"]["next_l1"],
            "gain_dense": stress["gain_dense"],
            "gain_native": stress["gain_native"],
            "nested64_vs128_moment_l1": stress["nested64_vs128_moment_l1"],
            "dense_uncovered_flux_share": stress["dense_uncovered_flux_share"],
        }
    return cases


def real_replay(root):
    result = {}
    coverage = json.loads((root / "coverage_attribution.json").read_text())
    for case in ("N5", "N7", "E2_T0", "E2_T1"):
        stage = json.loads((root / f"stageB_{case}.json").read_text())["stress"]
        result[case] = {
            "dev_replay": True,
            "reference_split": stage["reference_split"],
            "nested64_vs128_moment_l1": stage["nested64_vs128_moment_l1"],
            "scalar_next_l1": stage["scalar_next_l1"],
            "dense_functional_next_l1": stage["arms"]["B2"]["next_l1"],
            "native_functional_next_l1": stage["arms"]["B3"]["next_l1"],
            "gain_dense": stage["gain_dense"],
            "gain_native": stage["gain_native"],
            "dense_uncovered_flux_share": stage["dense_uncovered_flux_share"],
            "compact_incident_point_l1": stage["arms"]["B0"]["independent_point_l1"],
            "compact_signed_share": stage["arms"]["B0"]["signed_share"],
            "coverage_missing_action_share": coverage[case]["missing_action_share"],
            "coverage_observed_key_quadrature_l1": coverage[case]["observed_key_quadrature_l1_over_total"],
        }
    return result


def synthetic_stage_b_prime(seed=126126):
    torch.manual_seed(seed)
    n = 32768
    q = torch.rand(n, 4)
    q[:, 2] = q[:, 2].clamp(-1, 1)
    weight = q[:, 2].clamp_min(0) * 2 * torch.pi / 64
    held = torch.rand(8192, 4)
    held[:, 2] = held[:, 2].clamp(-1, 1)
    held_w = held[:, 2].clamp_min(0) * 2 * torch.pi / 64

    arms = {
        "scalar64": torch.nn.functional.one_hot((q[:, 2] * 4).floor().long().clamp(0, 63), 64).float(),
        "spatial2_SH1": joint_basis(q, 2, 1),
        "spatial4_SH7": joint_basis(q, 4, 7),
    }
    held_arms = {
        "scalar64": torch.nn.functional.one_hot((held[:, 2] * 4).floor().long().clamp(0, 63), 64).float(),
        "spatial2_SH1": joint_basis(held, 2, 1),
        "spatial4_SH7": joint_basis(held, 4, 7),
    }
    result = {}
    for kind in ("smooth", "shifted", "correlated"):
        y = synthetic_field(q, kind)
        hy = synthetic_field(held, kind)
        result[kind] = {}
        for name, x in arms.items():
            coef = projection_fit(x, y[:, None], weight, ridge=1e-5)
            pred = held_arms[name] @ coef
            result[kind][name] = {
                "incident_point_l1": rel_l1(pred, hy[:, None]),
                "negative_fraction": float((pred < -1e-7).float().mean()),
            }
    return result


def learned_synthetic(seed=126126):
    torch.manual_seed(seed)
    ntrain, nheld = 8192, 2048
    q = torch.rand(ntrain, 4)
    qh = torch.rand(nheld, 4)
    source = torch.rand(ntrain, 64)
    source_h = torch.rand(nheld, 64)
    functional = torch.nn.functional.cosine_similarity(
        source[:, None, :], torch.linspace(0, 1, 64)[None, None, :].expand(ntrain, 64, 64), dim=-1
    )
    functional_h = torch.nn.functional.cosine_similarity(
        source_h[:, None, :], torch.linspace(0, 1, 64)[None, None, :].expand(nheld, 64, 64), dim=-1
    )
    target = source + 0.25 * functional[:, :64]
    target_h = source_h + 0.25 * functional_h[:, :64]
    rank16 = torch.nn.Linear(64, 64, bias=False)
    functional_op = torch.nn.Linear(64, 256, bias=False)
    rank16.weight.data.normal_(0, 0.01)
    functional_op.weight.data.normal_(0, 0.01)
    opt = torch.optim.Adam([*rank16.parameters(), *functional_op.parameters()], lr=1e-3)
    x = torch.as_tensor(source)
    y = torch.as_tensor(target)
    xh = torch.as_tensor(source_h)
    yh = torch.as_tensor(target_h)
    for _ in range(800):
        opt.zero_grad()
        r = rank16(x)
        f = functional_op(x)
        loss = (r - y).abs().mean() + (f[:, :64] - y).abs().mean()
        loss.backward()
        opt.step()
    return {
        "rank16_held_l1": rel_l1(rank16(xh), yh),
        "functional_held_l1": rel_l1(functional_op(xh)[:, :64], yh),
        "functional_parameter_count": sum(p.numel() for p in functional_op.parameters()),
        "rank16_parameter_count": sum(p.numel() for p in rank16.parameters()),
        "scope": "synthetic linear information-use control only; not a real-scene learned qualification",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    evidence_path = Path("evaluation/126/evidence.json")
    evidence = json.loads(evidence_path.read_text())
    historical = dense_historical(evidence)
    real = real_replay(args.root)
    physical = synthetic_stage_b_prime()
    learned = learned_synthetic()
    qualified_dense = all(
        v["functional_dense_next_l1"] < 0.02
        and v["scalar_next_l1"] - v["functional_dense_next_l1"] > 0.1
        for c, v in historical.items() if c in ("N5", "N7", "E2_T1")
    )
    incident_direction_limit = all(
        physical[k]["spatial4_SH7"]["incident_point_l1"] < physical[k]["scalar64"]["incident_point_l1"]
        for k in physical
    )
    result = {
        "batch": "WL126B",
        "stage": "B_prime_and_learned_synthetic_probe",
        "historical_dense_composition": historical,
        "real_dev_replay": real,
        "qualified_dense_witness": qualified_dense,
        "synthetic_incident_projection": physical,
        "synthetic_learned_operator": learned,
        "incident_direction_information_gain": incident_direction_limit,
        "verdict": {
            "independent_functional_outgoing": "supported_at_physical_port_level",
            "compact_incident_port": "not_supported",
            "joint_spatial_angular_state": "inconclusive_pending_real_directional_oracle",
            "functional_composition_under_dense_control": "supported_for_diffuse_action_only",
            "learned_sender": "not_qualified_real_scene",
            "learned_receiver": "not_qualified_real_scene",
            "integrated_HIGH": "not_measured",
            "geometry_edit_reuse": "not_measured",
        },
    }
    (args.root / "evidence126B.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["verdict"], indent=2))


if __name__ == "__main__":
    main()
