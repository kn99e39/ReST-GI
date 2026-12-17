"""Train and run WL137's first bounded opaque / optical implementation."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from compose import D01
from ports import DEVICE, L, FrozenResponse, LambertMomentControl, ordered_inputs, sender

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/coflo137/primary"


def train_fields(seed, count, narrow=False):
    """Analytic planar Lambert targets with independently held point/shape/direction parameters."""
    rng = np.random.default_rng(seed)
    u = (np.arange(30) + .5) / 30
    uv = np.stack(np.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2)
    q = np.stack(np.meshgrid(np.linspace(0, 1, 3), np.linspace(0, 1, 3), indexing="ij"), -1).reshape(-1, 2)
    e, target = [], []
    for i in range(count):
        centre = rng.uniform(.03, .97, size=2)
        scale = rng.uniform(.06, .12, 2) if narrow else rng.uniform(.12, .6, 2)
        floor, mixture = rng.uniform(0, .7), rng.uniform(.15, .85)
        intensity = rng.uniform(.4, 1.8, 3)

        def eval_shape(p):
            shape = np.exp(-0.5 * np.square((p - centre) / scale).sum(-1))
            return (floor + shape[:, None]) * intensity

        values = eval_shape(uv)
        bn = np.repeat(rng.integers(0, 64, 2), len(uv))
        spatial = np.tile(uv, (2, 1))
        angular = np.repeat(rng.uniform(0, 1, (2, 2)), len(uv), axis=0)
        power = (np.concatenate((mixture * values, (1 - mixture) * values)) / len(uv)).astype("f")
        xyzt = torch.as_tensor(np.concatenate((spatial, angular), 1), dtype=torch.float32, device=DEVICE)
        idx, weights = L.W.SB.features(xyzt)
        address = torch.as_tensor(bn, device=DEVICE)[:, None] * 441 + idx
        state = torch.zeros((64 * 441, 3), device=DEVICE)
        state.index_add_(0, address.flatten(), (weights[..., None] * torch.as_tensor(power, device=DEVICE)[:, None]).reshape(-1, 3))
        e.append(ordered_inputs(state)[0])
        target.append(eval_shape(q) / np.pi)
    return torch.stack(e), torch.as_tensor(np.asarray(target), dtype=torch.float32, device=DEVICE)


def at_nodes(model, x, angular_ids):
    s = torch.nn.functional.softplus(model.S(model.Fs))
    # This evaluates the exact same angular kernel on selected training queries.
    a = torch.exp(model.A(model.Fa[:, angular_ids]).clamp(max=30)).reshape(model.n_ia, -1, model.R, 3)
    y = torch.einsum("oir,bijc->borjc", s, x)
    return torch.einsum("borjc,jkrc->bokc", y, a)


def scene_fields(seed, held=False):
    """Sample D01 source and composed inputs, independently of the target quadrature."""
    rng = np.random.default_rng(seed)
    shifts = ((.02, -.06, .06),) if held else ((-.12, 0., .08), (.1, 0., -.08))
    cohorts = {}
    for index, shift in enumerate(shifts):
        room = D01("SPH", moved=held, res=24, light_shift=shift)
        control = LambertMomentControl(room.carrier)
        key = seed + 100 * index
        direct = room.source(192, key + 1)
        flux = direct.reshape(room.carrier.n, -1, 3).sum((1, 2))
        top = torch.topk(flux, 12).indices
        others = torch.as_tensor(rng.choice(room.carrier.n, 12, replace=False), device=DEVICE)
        patches = torch.cat((top, others)).unique()
        direct_result = (patches, direct, room.source_at_nodes(patches, 256, key + 2))
        bounced = room.fly(control(direct), room.relation(8, key + 3))
        exact_source = room.source(384, key + 4)
        bounce_ref = room.fly(control(exact_source), room.relation(32, key + 5))
        bounce_result = (patches, bounced, control.irradiance(bounce_ref)[patches])
        del bounce_ref, exact_source
        optical, _, _ = room.optical_flight(131072, key + 6)
        optical_ref, _, _ = room.optical_flight(262144, key + 7)
        top_opt = torch.topk(optical.reshape(room.carrier.n, -1, 3).sum((1, 2)), 16).indices
        optical_result = (top_opt, optical, control.irradiance(optical_ref)[top_opt])
        del optical_ref
        for kind, (pid, e, reference) in zip(("area_light", "opaque_flight", "optical_exit"),
                                               (direct_result, bounce_result, optical_result)):
            x = ordered_inputs(e.reshape(room.carrier.n, -1, 3)[pid]).float()
            y = (reference / np.pi).float()
            valid = y.mean((1, 2)) > .001
            cohorts.setdefault(kind, []).append((x[valid], y[valid]))
    return {kind: tuple(torch.cat(part) for part in zip(*examples)) for kind, examples in cohorts.items()}


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.cuda.reset_peak_memory_stats()
    model = sender()
    train_x, train_y = train_fields(args.seed + 1, 72)
    val_x, val_y = train_fields(args.seed + 2, 24)
    sharp_x, sharp_y = train_fields(args.seed + 3, 24, narrow=True)
    data = {"analytic": (train_x, train_y)}
    held = {"held": (val_x, val_y), "sharp_held": (sharp_x, sharp_y)}
    if not args.analytic_only:
        data.update(scene_fields(args.seed + 20))
        held.update(scene_fields(args.seed + 40, held=True))
    labels = list(data)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    rows = []
    for step in range(args.steps):
        x, y = data[labels[step % len(labels)]]
        choice = rng.integers(len(x), size=8)
        nodes = rng.integers(model.n_oa, size=12)
        pred = at_nodes(model, x[choice], nodes)
        target = y[choice, :, None]
        loss = ((pred - target) / target.mean((1, 2, 3), keepdim=True).clamp_min(.02)).square().mean()
        assert bool(torch.isfinite(loss))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step + 1 == args.steps:
            row = {"step": step + 1, "loss": float(loss.detach())}
            print(row, flush=True)
            rows.append(row)
    with torch.no_grad():
        nodes = np.linspace(0, model.n_oa - 1, 80).astype(int)
        error = {}
        for name, (x, target) in held.items():
            pred = at_nodes(model, x, nodes)
            ref = target[:, :, None].expand_as(pred)
            error[name] = float(torch.linalg.vector_norm(pred - ref) / torch.linalg.vector_norm(ref))
    checkpoint = OUT / "opaque.pt"
    torch.save(model.state_dict(), checkpoint)
    metrics = dict(seed=args.seed, steps=args.steps, validation=error, trace=rows,
                   train_fields={k: len(v[0]) for k, v in data.items()},
                   held_fields={k: len(v[0]) for k, v in held.items()},
                   peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved(), weights_sha256=file_sha(checkpoint))
    (OUT / "training.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene(args):
    checkpoint = OUT / "opaque.pt"
    weight_hash = file_sha(checkpoint)
    dev = D01(args.fixture, args.moved, (.8, .45, .25) if args.rgb else (1., 1., 1.), args.res)
    model = sender()
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    model.eval()
    timings, images, metrics = {}, {}, {}
    for name in ("learned", "lambert"):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.no_grad():
            response = FrozenResponse(dev.carrier, model) if name == "learned" else LambertMomentControl(dev.carrier)
            frames, energy, optics = dev.run(response, kappa=args.kappa, source_spp=args.source_spp,
                                             atoms=args.atoms, spp=args.spp, seed=args.seed)
        images.update({f"{name}_{tag}": x.cpu().numpy() for tag, x in frames.items()})
        timings[name] = time.perf_counter() - start
        metrics[name] = dict(energy=energy, optics=optics,
                             peak_allocated=torch.cuda.max_memory_allocated(),
                             peak_reserved=torch.cuda.max_memory_reserved())
        del response, frames
    if args.moved or args.rgb:
        baseline = D01(args.fixture, res=args.res)
        response = FrozenResponse(baseline.carrier, model)
        frames, energy, _ = baseline.run(response, kappa=args.kappa, source_spp=args.source_spp,
                                         atoms=args.atoms, spp=args.spp, seed=args.seed, view=dev)
        images.update({f"stale_{tag}": x.cpu().numpy() for tag, x in frames.items()})
        metrics["stale"] = {"energy": energy, "weight_hash": weight_hash,
                            "transport_scene": baseline.be.revision(), "camera_scene": dev.be.revision()}
    assert file_sha(checkpoint) == weight_hash
    errors = {}
    for k, a in images.items():
        prefix, _, tag = k.partition("_")
        if prefix in ("learned", "stale"):
            b = images["lambert_" + tag]
            den = np.linalg.norm(b)
            errors[k] = float(np.linalg.norm(a - b) / den) if den else None
    prefix = args.artifact or (args.fixture + ("_moved" if args.moved else "") + ("_rgb" if args.rgb else ""))
    np.savez_compressed(OUT / f"{prefix}.npz", **images)
    configuration = {k: v for k, v in vars(args).items() if k != "run"}
    report = dict(config=configuration, scene=dev.be.revision(), weights_sha256=weight_hash, seconds=timings,
                  metrics=metrics, learned_vs_lambert_moment_l2=errors)
    (OUT / f"{prefix}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(prefix, timings, errors, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    tr = commands.add_parser("train")
    tr.set_defaults(run=train)
    tr.add_argument("--steps", default=600, type=int)
    tr.add_argument("--seed", default=13701, type=int)
    tr.add_argument("--analytic-only", action="store_true")
    sc = commands.add_parser("scene")
    sc.set_defaults(run=scene)
    sc.add_argument("fixture", choices=("SPH", "NONE"))
    sc.add_argument("--moved", action="store_true")
    sc.add_argument("--rgb", action="store_true")
    sc.add_argument("--artifact", type=artifact_name,
                    help="Use a distinct output name for an alternate presentation render.")
    for name, default in (("kappa", 8), ("source-spp", 128), ("atoms", 65536), ("spp", 8), ("res", 64), ("seed", 13703)):
        sc.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    args.run(args)


def artifact_name(value):
    if not value or not value.replace("_", "").isalnum():
        raise argparse.ArgumentTypeError("Use letters, digits and underscores for the artifact name")
    return value


if __name__ == "__main__":
    main()
