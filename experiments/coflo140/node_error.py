"""Error of the state values themselves, node by node, of trained Global generators (training_eval.py compares fluxes per patch and direction bin).

    python node_error.py <protocol.json> --records DIR --generator NAME=CKPT [...] [--out FILE] [--set key=value ...]

Reads two records of independent packets of a training that keeps them (scene_train.py --records), its validation record and the one its
output scale was initialised with; no weight was fitted to either. Rows: global_training.evaluate_nodes. --set: the settings of the training
that name its records (seeds, launches), as for scene_train.py."""

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--records", required=True)
    ap.add_argument("--generator", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    import scenes
    from relation_train import configuration
    P = scenes.protocol(a.protocol)
    T = P["training"]
    T.update((k, json.loads(v)) for k, v in (x.split("=", 1) for x in a.set))
    adapter, car, mats, layout, spatial, ops = configuration(P)
    from coflo.training import global_training as GT
    from scene_train import KeptRecords, frame_of
    models = {name: GT.load(path)[0] for name, path in (text.split("=", 1) for text in a.generator)}
    relations = {0: (scenes.patch_geometry(P, adapter, car, mats, ops, frame_of(car), any(m.sight for m in models.values())), spatial)}
    pair = []
    for launches, seed, visit in ((T["validation_launches"], T["validation_seed"], 0), (T["launches"], T["record_seed"], -1)):
        source = GT.OnlineRecords(lambda index: (adapter, car, mats.group_scale), 1, ops, P["depth"], frame_of(car), launches=launches, packets=T["packets"],
                                  seed=seed, relation_rays=P["relation_rays"], layout=lambda carrier: layout, features=mats.features, relations=relations,
                                  floor=T.get("floor", .05), population=T.get("population"))
        if not (Path(a.records) / f"record_{seed}_0_{visit + 1}.pt").exists():
            raise SystemExit(f"no record {seed} of visit {visit} in {a.records}")
        pair.append(KeptRecords(source, a.records, layout, relations).load(0, visit).keep_on_host())
        GT.release_device_memory()
    rows = {}
    for name, model in models.items():
        rows[name] = GT.evaluate_nodes(model, *pair, ops)
        print(f"{name:20s}", "  ".join(f"{k} {v:.4f} ± {rows[name][k + '_se']:.4f}" for k, v in rows[name].items() if not k.endswith("_se")), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(protocol=P.get("name"), scene=P["scene"], generators=a.generator, records=[r.info for r in pair], rows=rows,
                                               peak_gb=torch.cuda.max_memory_allocated() / 1e9), indent=1, default=str), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
