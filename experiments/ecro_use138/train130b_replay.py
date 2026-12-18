"""Retrain the original WL130B smooth C2 seeds using the canonical Stage T settings."""

import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "results/coflo138/wl130b_retrain"
BASELINE = ROOT / "results/mch130/stageT"
sys.path.insert(0, str(HERE.parent / "ecro_mch130"))


def train():
    import torch
    import stage130 as stage

    common = stage.CM
    protocol = common.protocol()
    config = protocol["stageT"]
    out = RUN / "stageT"
    log = common.Log(out / "log.txt")
    original = json.loads((BASELINE / "stageT.json").read_text(encoding="utf-8"))["materials"]["SMOOTH"]
    results = {}
    for seed in config["seeds"]:
        report = out / f"seed{seed}.json"
        checkpoint = out / f"C2_SMOOTH_seed{seed}.pt"
        historical = BASELINE / checkpoint.name
        assert common.sha_file(historical) == original[str(seed)]["checkpoint_sha256"]
        if report.is_file():
            results[seed] = json.loads(report.read_text(encoding="utf-8"))
            assert results[seed]["checkpoint_sha256"] == common.sha_file(checkpoint)
            continue

        torch.cuda.reset_peak_memory_stats()
        model, result = stage.L.train(
            False, seed, config["n_train"], config["n_val"], config["steps"],
            batch=config["batch"], lr=config["lr"], M=config["M_tau"], log=log
        )
        result["peak_gpu_bytes_training"] = torch.cuda.max_memory_allocated()
        result["interface"] = stage.L.interface_eval(model, False, M=config["M_eval"], n_grid=config["n_grid"])
        result["gate"] = stage.gate_t(protocol, result["interface"], False)
        result["historical_param_hash"] = original[str(seed)]["param_hash"]
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, checkpoint)
        result["checkpoint_sha256"] = common.sha_file(checkpoint)
        common.jd(result, report)
        results[seed] = result
        log("SMOOTH", seed, f'{result["seconds"]:.1f} s', "G_T", result["gate"]["pass"])
    record = {
        "env": common.env(), "stageT": config, "role": "WL130B smooth C2 retraining",
        "materials": {"SMOOTH": results}, "all_smooth_gates_pass": all(r["gate"]["pass"] for r in results.values()),
    }
    common.jd(record, out / "stageT.json")
    return record["all_smooth_gates_pass"]


if __name__ == "__main__":
    sys.exit(0 if train() else 2)
