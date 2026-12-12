"""WL126D Stage 0: replay and audit WL126C Stage B' and Stage C with historical seeds.

The replay imports the unchanged WL126C functions and reproduces the stored
historical numbers, then reports corrected or additional measurements beside
them. It does not overwrite any WL126/B/C artifact.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for label in ("ecro_dft126", "ecro_dft126c", "ecro_fs125b"):
    sys.path.insert(0, str(HERE.parent / label))

import incident126c as I  # noqa: E402
import learn126c as LC  # noqa: E402
from ports126 import Basis, configure, dense, evaluate, json_write, scalar_projection  # noqa: E402
from data125a import read  # noqa: E402
from couple126 import PRIMARY, capture, make, receiver_selection, trace_bank  # noqa: E402
from physical126 import choose  # noqa: E402

R256_WL126B = Basis("sh", degree=3, xy=4)
KINDS = ("diffuse", "shifted", "narrow", "correlated")


def rel(pred, ref):
    return float((pred - ref).abs().sum() / ref.abs().sum().clamp_min(1e-20))


def actions_fixed(q, y, w, albedo):
    """Same test functionals as WL126C, but the diffuse action uses the bank
    measure once: ww = cos(theta) * d(omega) already carries the cosine."""
    out = I.receiver_actions(q, y, w, albedo)
    q = I.tensor(q)
    y = I.tensor(y)
    w = I.tensor(w)
    albedo = I.tensor(albedo)
    probe = dense(q, I.tensor(torch.zeros(len(q), dtype=torch.long), torch.long), I.SPATIAL4)
    out["diffuse"] = (probe.T @ (y * w[:, None])) * albedo[None, :] / math.pi
    return out


# ---------------------------------------------------------------- Stage C ---

def count(module):
    return int(sum(p.numel() for p in module.parameters()))


def ridge_fit(x, y, lam):
    """Ridge with unpenalised bias in the dual form when features exceed samples."""
    mx = x.mean(0, keepdim=True)
    my = y.mean(0, keepdim=True)
    xc = (x - mx).double()
    yc = (y - my).double()
    n, d = xc.shape
    if d > n:
        k = xc @ xc.T
        a = torch.linalg.solve(k + lam * torch.eye(n, device=x.device, dtype=k.dtype), yc)
        w = xc.T @ a
    else:
        g = xc.T @ xc
        w = torch.linalg.solve(g + lam * torch.eye(d, device=x.device, dtype=g.dtype), xc.T @ yc)
    return lambda z: ((z - mx).double() @ w + my.double()).float()


def stage_c(hist_root):
    record = {}
    for seed in (126301, 126302):
        train = LC.build_dataset(96, seed)
        held = LC.build_dataset(24, seed + 10000)
        hist = json.loads((hist_root / f"stageC_{seed}.json").read_text())
        state = torch.load(hist_root / f"stageC_{seed}.pt", map_location="cuda", weights_only=True)
        joint = LC.JointFunctional().cuda()
        joint.load_state_dict(state["joint"])
        scalar = LC.ScalarControl().cuda()
        scalar.load_state_dict(state["scalar"])
        r16 = LC.RankControl(16).cuda()
        r16.load_state_dict(state["rank16"])
        r256 = LC.RankControl(256).cuda()
        r256.load_state_dict(state["rank256"])
        joint.eval()
        with torch.no_grad():
            coeff_pred, joint_pred = joint(held["scalar"])
            replay = {
                "joint_action_l1": rel(joint_pred, held["target"]),
                "scalar_action_l1": rel(scalar(held["scalar"]), held["target"]),
                "rank16_action_l1": rel(r16(held["scalar"]), held["target"]),
                "rank256_action_l1": rel(r256(held["scalar"]), held["target"]),
                "joint_coeff_l1": rel(coeff_pred, held["coeff"]),
                "held_target_range": float((held["target"].amax(0) - held["target"].amin(0)).max()),
            }
        reproduction = {k: dict(historical=hist[k], replay=v, abs_diff=abs(hist[k] - v)) for k, v in replay.items()}

        xs, xh = train["scalar"], held["scalar"]
        ts, th = train["target"], held["target"]
        # Information available to every WL126C arm: the scalar64 bin means.
        input_stats = dict(
            mean=float(xs.mean()),
            per_bin_std_over_samples_mean=float(xs.std(0).mean()),
            per_bin_std_over_samples_max=float(xs.std(0).max()),
            max_abs_dev_from_half=float((xs - 0.5).abs().max()),
            clamped_point_fraction=float((train["y"][..., 0] <= 0).float().mean()),
        )
        const = ts.mean(0, keepdim=True).expand_as(th)
        baselines = {"constant_train_mean_predictor": rel(const, th)}
        for lam in (1e-6, 1e-3, 1e-1, 1e1):
            baselines[f"ridge_scalar_lambda_{lam:g}"] = rel(ridge_fit(xs, ts, lam)(xh), th)
            baselines[f"ridge_true_local441_coeff_lambda_{lam:g}"] = rel(
                ridge_fit(train["coeff"], ts, lam)(held["coeff"]), th)
            baselines[f"ridge_true_dense_field_lambda_{lam:g}"] = rel(
                ridge_fit(train["y"][..., 0], ts, lam)(held["y"][..., 0]), th)
        # The action target is a mass-normalised functional of the full field.
        target_stats = dict(
            held_range_per_action=(th.amax(0) - th.amin(0)).tolist(),
            held_std_per_action=th.std(0).tolist(),
            held_mean_per_action=th.mean(0).tolist(),
        )
        record[str(seed)] = dict(
            reproduction=reproduction,
            input_information=input_stats,
            reference_predictors_on_held=baselines,
            target=target_stats,
            parameters=dict(sender=count(joint.sender), receiver=count(joint.receiver),
                            scalar=count(scalar), rank16=count(r16), rank256=count(r256)),
            train_samples=96,
            held_samples=24,
            steps_recorded_in_trace=[t["step"] for t in hist["traces"]],
        )
    return record


# ---------------------------------------------------------- Stage B' replay ---

def bprime_case(tag, physical_root, stored):
    ctx, cfg, sss = make(tag)
    relation = capture(ctx)
    hit, _, _ = ctx.state_rays()
    meta = json.loads(str(read(physical_root / "physical" / f"{tag}.npz")["meta"]))
    groups = meta["groups"]
    recomputed = choose(ctx, relation, sss)
    group_check = all(np.array_equal(np.asarray(groups[k]), np.asarray(v)) for k, v in recomputed.items())
    stress_name = "sphere" if sss else "panel"
    stress = np.asarray(groups[stress_name])
    broad = np.concatenate([v for k, v in groups.items() if k != stress_name])
    recv = receiver_selection(ctx, hit, {"stress": stress, "opaque": broad})
    out = dict(groups_match_recomputed_choice=bool(group_check))
    for group_name, patches in (("stress", stress), ("opaque", broad)):
        rp = recv[group_name]
        n = len(rp)
        albedo = torch.as_tensor(ctx.mats.states[ctx.G.PMAT[rp]][:, [0, 8, 16]], dtype=torch.float32, device="cuda")
        banks = []
        for half in range(2):
            seed = 1265521 + PRIMARY.index(tag) * 1207723 + (0 if group_name == "stress" else 137743) + half * 1000003
            banks.append(trace_bank(ctx, rp, np.sort(patches), cfg, sss, seed, 128))

        def view(bank):
            q = I.tensor(bank["q"]).reshape(n, -1, 4)
            b = I.tensor(bank["bn"], torch.long).reshape(n, -1)
            w = I.tensor(bank["ww"]).reshape(n, -1)
            raw = I.tensor(bank["ref"]).reshape(2, n, -1, 3)
            return q, b, w, raw

        fq, fb, fw, fraw = view(banks[0])
        hq, hb, hw, hraw = view(banks[1])
        fy = fraw.mean(0)
        hy = hraw.mean(0)
        identical_halves = bool(torch.equal(hraw[0], hraw[1]))
        coefs = {k: [] for k in ("P2_incident16", "P3_incident324_label256", "P3b_incident256_wl126b", "P4_local441",
                                 "P1_scalar64_fitbank")}
        for i in range(n):
            coefs["P2_incident16"].append(I.fit_linear(fq[i], fb[i], fy[i], fw[i], I.R16))
            coefs["P3_incident324_label256"].append(I.fit_linear(fq[i], fb[i], fy[i], fw[i], I.R256))
            coefs["P3b_incident256_wl126b"].append(I.fit_linear(fq[i], fb[i], fy[i], fw[i], R256_WL126B))
            c441, _ = I.fit_local(fq[i].reshape(64, -1, 4), fb[i].reshape(64, -1), fy[i].reshape(64, -1, 3),
                                  fw[i].reshape(64, -1), I.LOCAL441)
            coefs["P4_local441"].append(c441)
            coefs["P1_scalar64_fitbank"].append(scalar_projection(fq[i], fb[i], fy[i], fw[i]))

        arms = ("P1_scalar64_heldbank_insample", "P1_scalar64_fitbank", "P2_incident16", "P3_incident324_label256",
                "P3b_incident256_wl126b", "P4_local441")
        field = {a: [] for a in arms}
        neg = {a: [] for a in arms}
        act_hist = {a: [] for a in arms}
        act_fix = {a: [] for a in arms}
        direct_hist, direct_fix, direct_fix_fitbank = [], [], []
        floor_num, floor_den = 0.0, 0.0
        for i in range(n):
            q, b, w, y = hq[i], hb[i], hw[i], hy[i]
            preds = {
                "P1_scalar64_heldbank_insample": scalar_projection(q, b, y, w)[b],
                "P1_scalar64_fitbank": coefs["P1_scalar64_fitbank"][i][b],
                "P2_incident16": dense(q, b, I.R16) @ coefs["P2_incident16"][i],
                "P3_incident324_label256": dense(q, b, I.R256) @ coefs["P3_incident324_label256"][i],
                "P3b_incident256_wl126b": dense(q, b, R256_WL126B) @ coefs["P3b_incident256_wl126b"][i],
                "P4_local441": evaluate(q, b, coefs["P4_local441"][i], I.LOCAL441),
            }
            direct_hist.append(I.receiver_actions(q, y, w, albedo[i]))
            direct_fix.append(actions_fixed(q, y, w, albedo[i]))
            direct_fix_fitbank.append(actions_fixed(fq[i], fy[i], fw[i], albedo[i]))
            floor_num += float((((hraw[0, i] - hraw[1, i]) / 2).abs() * w[:, None]).sum())
            floor_den += float((y.abs() * w[:, None]).sum())
            for a, p in preds.items():
                field[a].append(I.rel_l1(p * w[:, None], y * w[:, None]))
                neg[a].append(float((p * w[:, None] < -1e-7).float().mean()))
                act_hist[a].append(I.receiver_actions(q, p, w, albedo[i]))
                act_fix[a].append(actions_fixed(q, p, w, albedo[i]))

        def pooled(rows, ref):
            res = {}
            for k in KINDS:
                res[k] = rel(torch.stack([r[k] for r in rows]), torch.stack([r[k] for r in ref]))
            return res

        mag = {k: float(torch.stack([r[k] for r in direct_fix]).abs().sum()) for k in KINDS}
        hist_group = stored[tag][group_name]
        rep = {}
        for a_new, a_old in (("P1_scalar64_heldbank_insample", "P1_scalar64"), ("P2_incident16", "P2_incident16"),
                             ("P3_incident324_label256", "P3_incident256"), ("P4_local441", "P4_local441")):
            rep[a_old] = dict(field_hist=hist_group["field_l1"][a_old], field_replay=float(np.mean(field[a_new])),
                              narrow_action_hist=hist_group["action_l1"][a_old]["narrow"],
                              narrow_action_replay=pooled(act_hist[a_new], direct_hist)["narrow"])
        out[group_name] = dict(
            receivers=rp.tolist(),
            reproduction=rep,
            held_halves_identical=identical_halves,
            pointwise_reference_noise_floor=floor_num / max(floor_den, 1e-20),
            field_l1={a: float(np.mean(v)) for a, v in field.items()},
            negative_fraction={a: float(np.mean(v)) for a, v in neg.items()},
            action_l1_historical_measure={a: pooled(v, direct_hist) for a, v in act_hist.items()},
            action_l1_fixed_diffuse_measure={a: pooled(v, direct_fix) for a, v in act_fix.items()},
            direct_action_bank_split=pooled(direct_fix_fitbank, direct_fix),
            direct_action_magnitude_relative_to_diffuse={k: mag[k] / max(mag["diffuse"], 1e-20) for k in KINDS},
            p3_label_check=dict(wl126c_basis=str(I.R256), size=I.R256.size,
                                wl126b_basis=str(R256_WL126B), wl126b_size=R256_WL126B.size),
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--hist", type=Path, default=Path("results/dft126c/primary"))
    p.add_argument("--physical", type=Path, default=Path("results/dft126/primary"))
    p.add_argument("--part", choices=("C", "B", "all"), default="all")
    a = p.parse_args()
    configure()
    a.root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    result = {"batch": "WL126D", "stage": "0_audit_replay", "historical_seeds": True}
    if a.part in ("C", "all"):
        result["stageC"] = stage_c(a.hist)
        json_write(a.root / "audit_stageC.json", result["stageC"])
        print("stage C audit done", round(time.perf_counter() - t0, 1), flush=True)
    if a.part in ("B", "all"):
        stored = json.loads((a.hist / "incident126C.json").read_text())["real"]
        result["stageBprime"] = {}
        for tag in PRIMARY:
            result["stageBprime"][tag] = bprime_case(tag, a.physical, stored)
            json_write(a.root / f"audit_bprime_{tag}.json", result["stageBprime"][tag])
            print(tag, "done", round(time.perf_counter() - t0, 1), flush=True)
    result["seconds"] = time.perf_counter() - t0
    json_write(a.root / "audit_replay.json", result)


if __name__ == "__main__":
    main()
