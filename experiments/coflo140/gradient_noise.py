"""Gradient noise of the two parts of a training step on a mesh scene (global_training.train, every_patch), at given generators.

    python gradient_noise.py <protocol.json> --records DIR --generator NAME=CKPT [...] [--chunks 16] [--out FILE]

Records: the first two of a training that keeps them (scene_train.py --records), same configuration, independent packets. For a generator:
  nodes   gradient of the loss of WL140 on `chunk` random patches, over --chunks draws from the first record; signal is the norm of their mean
          with its noise taken off, noise the root of the summed variance of one draw
  bins    gradient of the loss over every patch per direction bin on both records; signal is the norm of the mean with its noise taken off,
          noise what one record adds
Written as one JSON line per generator: signal, noise, the angle between the two mean gradients, and the seconds of one gradient of either."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--records", required=True)
    ap.add_argument("--generator", nargs="+", required=True)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import scenes
    from relation_train import configuration
    P = scenes.protocol(HERE / a.protocol if not Path(a.protocol).exists() else a.protocol)
    T = P["training"]
    adapter, car, mats, layout, spatial, ops = configuration(P)
    from coflo.training import global_training as GT
    from coflo.transport.generator import PatchGeometry
    from scene_train import KeptRecords, frame_of
    frame = frame_of(car)
    geo = PatchGeometry(car, *scenes.kept_fractions(P, adapter, car), GT.patch_response_features(car, mats.group_scale, ops, mats.features), frame)
    source = GT.OnlineRecords(lambda index: (adapter, car, mats.group_scale), 1, ops, P["depth"], frame, launches=T["launches"], packets=T["packets"],
                              seed=T["record_seed"], relation_rays=P["relation_rays"], layout=lambda carrier: layout, features=mats.features,
                              relations={0: (geo, spatial)}, floor=T.get("floor", .05), population=T.get("population"))
    records = KeptRecords(source, a.records, layout, {0: (geo, spatial)})
    kind, chunk = T.get("normaliser", "target"), T["chunk"]
    lines = []
    for text in a.generator:
        name, path = text.split("=", 1)
        model, _ = GT.load(path)
        model.train()

        def gradient(loss):
            model.zero_grad(set_to_none=True)
            loss.backward()
            return torch.cat([p.grad.flatten() for p in model.parameters()]).double()

        gen, draws, bins, seconds = torch.Generator().manual_seed(5), [], [], {}
        for k in range(2):
            r = records.load(0, k)
            r.bins()
            GT.bin_response(r, ops)
            torch.cuda.synchronize()
            t = time.time()
            bins.append(gradient(GT.bin_loss(model, r, ops, kind)))
            torch.cuda.synchronize()
            seconds["bins"] = time.time() - t
            if k == 0:
                for i in range(a.chunks + 1):                                       # the first draw stages the operators and is not timed
                    if i == 1:
                        torch.cuda.synchronize()
                        t = time.time()
                    g = gradient(GT.chunk_loss(model, r, ops, torch.randperm(car.NP, generator=gen)[:chunk].cuda(), kind=kind))
                    if i:
                        draws.append(g)
                torch.cuda.synchronize()
                seconds["nodes"] = (time.time() - t) / a.chunks
            del r
            GT.clear_for_tracing(ops)
        g = torch.stack(draws)
        mean, var = g.mean(0), float(g.var(0).sum())
        both, own = (bins[0] + bins[1]) / 2, float(((bins[0] - bins[1]) ** 2).sum()) / 2
        signal = lambda m, v: math.sqrt(max(float((m ** 2).sum()) - v, 0.))
        line = dict(generator=name, chunk=chunk, patches=car.NP, weight=math.sqrt(chunk / car.NP),
                    nodes=dict(signal=signal(mean, var / len(g)), noise=math.sqrt(var)), bins=dict(signal=signal(both, own / 2), noise=math.sqrt(own)),
                    cosine=float((mean @ both) / (mean.norm() * both.norm())), seconds=seconds, peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        print(json.dumps(line), flush=True)
        lines.append(line)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(protocol=P.get("name"), scene=P["scene"], rows=lines), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
