import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_dft126"))
sys.path.insert(0, str(HERE.parent / "ecro_fs125b"))
from ports126 import Basis, dense, positive_fit, evaluate
from source125b import configure


LOCAL441 = Basis("local", xy=3, angle=7)
NB = 64
COEFF = 441 * NB


def tensor(x, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.detach().to(device="cuda", dtype=dtype)
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device="cuda")


def field(q, seed):
    u, v, z, p = q.unbind(-1)
    rng = torch.Generator(device="cuda")
    rng.manual_seed(seed)
    ax = torch.randn(1, device="cuda", generator=rng)
    ay = torch.randn(1, device="cuda", generator=rng)
    spatial = ax * u + ay * v
    center_z = 0.55 + 0.20 * torch.rand(1, device="cuda", generator=rng)
    center_p = torch.rand(1, device="cuda", generator=rng)
    dp = (p - center_p + 0.5).remainder(1) - 0.5
    narrow = torch.exp(-((z - center_z) / (0.08 + 0.04 * torch.rand(1, device="cuda", generator=rng))).square()
                       - (dp / (0.04 + 0.04 * torch.rand(1, device="cuda", generator=rng))).square())
    shifted = torch.exp(-((z - (0.58 + 0.12 * u)) / 0.10).square()
                        - ((p - (0.44 + 0.12 * v)) / 0.18).square())
    base = 0.35 + 0.25 * z
    return (base + 1.20 * narrow + 0.60 * spatial + 0.70 * shifted).clamp_min(0)


def action(q, y, seed):
    u, v, z, p = q.unbind(-1)
    diffuse = (y * z.clamp_min(0)).sum()
    shifted = (y * torch.exp(-((z - 0.58) / 0.11).square() -
                              ((p - 0.44) / 0.22).square())).sum()
    narrow = (y * torch.exp(-((z - 0.72) / 0.045).square() -
                            ((p - 0.31) / 0.10).square())).sum()
    correlated = (y * (u < 0.25 + 0.42 * v).to(y.dtype) *
                  torch.exp(-((z - 0.53) / 0.12).square() -
                            ((p - 0.23) / 0.16).square())).sum()
    scale = y.abs().sum().clamp_min(1e-12)
    return torch.stack((diffuse, shifted, narrow, correlated)) / scale


def local_coeff(q, bn, y):
    q = q.reshape(64, -1, 4)
    bn = bn.reshape(64, -1)
    y = y.reshape(64, -1, 3)
    w = q[..., 2].clamp_min(0).reshape(64, -1)
    coeff = []
    for i in range(0, 64, 8):
        j = slice(i, i + 8)
        bx = dense(q[j], bn[j], LOCAL441)
        cy, _ = positive_fit(bx, y[j], w[j], steps=48)
        coeff.append(cy)
    return torch.cat(coeff, dim=0)[..., 0].reshape(-1)


class FunctionalSender(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NB, 256),
            nn.SiLU(),
            nn.Linear(256, COEFF),
        )

    def forward(self, x):
        return self.net(x)


class FunctionalReceiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(COEFF, 512),
            nn.SiLU(),
            nn.Linear(512, 128),
            nn.SiLU(),
        )
        self.out = nn.Linear(128, 4)

    def forward(self, x):
        return self.out(self.encoder(x))


class JointFunctional(nn.Module):
    def __init__(self):
        super().__init__()
        self.sender = FunctionalSender()
        self.receiver = FunctionalReceiver()

    def forward(self, x):
        coeff = self.sender(x)
        return coeff, self.receiver(coeff)


class ScalarControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(NB, 4)

    def forward(self, x):
        return self.out(x)


class RankControl(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.out = nn.Linear(NB, rank)
        self.read = nn.Linear(rank, 4)

    def forward(self, x):
        return self.read(self.out(x))


def rel(pred, ref):
    pred = pred.detach()
    ref = ref.detach()
    return float((pred - ref).abs().sum() / (ref.abs().sum().clamp_min(1e-12)))


def build_dataset(count, seed):
    rng = np.random.default_rng(seed)
    qs = []
    ys = []
    scalar = []
    coeff = []
    target = []
    for i in range(count):
        draw = torch.quasirandom.SobolEngine(4, scramble=True, seed=seed + i * 101).draw(NB * 128).cuda()
        b = torch.arange(NB, device="cuda")[:, None].expand(-1, 128).reshape(-1)
        draw[:, 2] = (draw[:, 2] + b // 16) * 0.25
        draw[:, 3] = (draw[:, 3] + b % 16) / 16
        y = field(draw, seed + i * 1009)[:, None].expand(-1, 3)
        mean = y.new_zeros((NB, 3)).index_add_(0, b, y)
        mass = y.new_zeros(NB).index_add_(0, b, torch.ones_like(y[:, 0]))
        mean = mean / mass[:, None].clamp_min(1)
        mean_by_bin = mean[b]
        y = (y - mean_by_bin + 0.5).clamp_min(0)
        sm = y.new_zeros((NB, 3)).index_add_(0, b, y)
        smass = y.new_zeros(NB).index_add_(0, b, torch.ones_like(y[:, 0]))
        sm = (sm / smass[:, None].clamp_min(1)).mean(-1)
        coeff.append(local_coeff(draw, b, y))
        target.append(action(draw, y[:, 0], seed + i))
        scalar.append(sm)
        qs.append(draw)
        ys.append(y)
    return {
        "q": torch.stack(qs),
        "y": torch.stack(ys),
        "scalar": torch.stack(scalar),
        "coeff": torch.stack(coeff),
        "target": torch.stack(target),
    }


def train_control(model, x, y, steps, lr=1e-3):
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        opt.zero_grad()
        pred = model(x)
        loss = (pred - y).abs().mean()
        loss.backward()
        opt.step()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--train", type=int, default=96)
    parser.add_argument("--held", type=int, default=24)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seeds", nargs="+", type=int, default=[126301, 126302])
    args = parser.parse_args()
    configure()
    args.root.mkdir(parents=True, exist_ok=True)

    traces = {}
    for seed in args.seeds:
        train = build_dataset(args.train, seed)
        held = build_dataset(args.held, seed + 10000)
        joint = JointFunctional().cuda()
        opt = torch.optim.AdamW(joint.parameters(), lr=1e-3)
        for step in range(args.steps):
            ix = torch.randperm(args.train, device="cuda")[:32]
            opt.zero_grad()
            coeff, pred = joint(train["scalar"][ix])
            coeff_loss = (coeff - train["coeff"][ix]).abs().mean()
            action_loss = (pred - train["target"][ix]).abs().mean()
            loss = coeff_loss + action_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(joint.parameters(), 5.)
            opt.step()
            if step in (0, args.steps - 1):
                traces.setdefault(str(seed), []).append({
                    "step": step,
                    "coefficient_loss": float(coeff_loss.detach()),
                    "action_loss": float(action_loss.detach()),
                })

        joint.eval()
        with torch.no_grad():
            coeff_pred, joint_pred = joint(held["scalar"])
        scalar_model = train_control(ScalarControl().cuda(), held if False else train["scalar"], train["target"], args.steps)
        rank16 = train_control(RankControl(16).cuda(), train["scalar"], train["target"], args.steps)
        rank256 = train_control(RankControl(256).cuda(), train["scalar"], train["target"], args.steps)

        scalar_pred = scalar_model(held["scalar"])
        rank16_pred = rank16(held["scalar"])
        rank256_pred = rank256(held["scalar"])

        result = {
            "joint_action_l1": rel(joint_pred, held["target"]),
            "scalar_action_l1": rel(scalar_pred, held["target"]),
            "rank16_action_l1": rel(rank16_pred, held["target"]),
            "rank256_action_l1": rel(rank256_pred, held["target"]),
            "joint_coeff_l1": rel(coeff_pred, held["coeff"]),
            "held_target_range": float((held["target"].amax(0) - held["target"].amin(0)).max()),
            "traces": traces[str(seed)],
        }
        torch.save(
            {
                "joint": joint.state_dict(),
                "scalar": scalar_model.state_dict(),
                "rank16": rank16.state_dict(),
                "rank256": rank256.state_dict(),
            },
            args.root / f"stageC_{seed}.pt",
        )
        (args.root / f"stageC_{seed}.json").write_text(json.dumps(result, indent=2))
    records = {str(seed): json.loads((args.root / f"stageC_{seed}.json").read_text()) for seed in args.seeds}
    joint_pass = all(
        r["joint_action_l1"] + 0.10 * max(r["rank16_action_l1"], 1e-12) < r["rank16_action_l1"]
        for r in records.values()
    )
    source_distinct = all(
        r["held_target_range"] > 0.10
        for r in records.values()
    )
    passed = joint_pass and source_distinct
    final = {
        "batch": "WL126C",
        "stage": "C_learned_functional_response",
        "seeds": records,
        "gates": {
            "joint_action_vs_rank16": joint_pass,
            "source_distinguishable": source_distinct,
        },
        "decision": "PASS_STAGE_C" if passed else "STOP_LEARNED_H2_INFORMATION_OR_OPERATOR_LIMIT",
        "next_stage": "Stage D/E" if passed else "No Stage D/E",
    }
    (args.root / "stageC.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
