"""Verify experiment completeness, historical baseline identity and physical accounting."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("O0", "OA", "OB", "OC", "OD", "OCB")
FIELDS = ("input", "exit_total", "absorbed", "masked", "lost", "trapped")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    results = parser.parse_args().run
    z = load(results / "zero/baseline.json")
    a = load(results / "a/a.json")
    b = load(results / "b/b.json")
    c = load(results / "c/c.json")
    d = load(results / "d_confirm/d.json")
    h = load(results / "historical/historical.json")
    assert z["authenticated"] and load(results / "full/identity.json")["complete"] and h["complete"]
    archive = torch.load(ROOT / "results/cam130a/scenes/B_SPH/maps.pt", weights_only=False, map_location="cpu")
    current = torch.load(results / "full/B_SPH_O0_maps.pt", weights_only=False, map_location="cpu")
    baseline_maps = {key: torch.equal(value, archive[key]["maps"]) for key, value in current.items()}
    assert all(baseline_maps.values())
    assert all(m["pass"] for item in (*a["sphere"].values(), a["prism"], a["rough"])
               if isinstance(item, dict) and "map_comparisons" in item for m in item["map_comparisons"].values())
    assert a["rough"]["rng_equal"]
    for name, fixture in b["fixtures"].items():
        for fraction, case in fixture["cases"].items():
            check = case["entry_bound_check"]
            led = case["candidate_ledger"]
            assert check["receiver_within_bound"] and check["exits_within_bound"], (name, fraction)
            assert led["orders"] <= 64 and led["closure_rel"] < 1e-9
    assert c["fixtures"]["E2_MOV"]["reused_original_operator"] and d["fixtures"]["E2_MOV"]["reused_original_operator"]
    assert not c["fixtures"]["E4_TSPH2"]["reused_original_operator"]
    assert not d["fixtures"]["E4_TSPH2"]["reused_original_operator"]
    assert c["camera_v0"]["tagged"]["pass"] and c["camera_v0"]["truncated"]["pass"]
    schedule = {
        "B_SPH": ARMS, "E2_MOV": ("OB", "OC", "OD", "OCB"),
        "E4_TSPH2": ("O0", "OC", "OCB"),
    }
    worst_closure = 0.0
    for scene, arms in schedule.items():
        for arm in arms:
            case = load(results / "full" / f"{scene}_{arm}.json")
            for family in case["ledgers"].values():
                ledger = family["ledger"]
                assert ledger["orders"] <= 64 and all(np.isfinite(ledger[key]).all() for key in FIELDS)
                # The inherited accumulator lacks the adaptive omission field. That separate
                # field is preserved by the experiment hook and reconciled across families.
                if arm not in ("OB", "OCB"):
                    worst_closure = max(worst_closure, ledger["closure_rel"])
            if arm in ("OB", "OCB"):
                total = np.zeros(3)
                for family in case["ledgers"].values():
                    ledger = family["ledger"]
                    total += np.asarray(ledger["input"])
                    for key in FIELDS[1:]:
                        total -= ledger[key]
                err = total - case["counts"]["omitted_rgb"]
                assert np.abs(err).max() < 1e-8 * max(sum(abs(total)), 1), (scene, arm, err)
            if scene == "E4_TSPH2":
                path = results / "full" / f"{scene}_{arm}_maps.pt"
                assert all(int(torch.count_nonzero(v[..., 1])) == 0 for v in torch.load(path, weights_only=False).values())
    expected = {"S128": {"OA", "OB", "OC", "OD", "OCB"}, "L132": {"OB"}}
    for wl, cases in expected.items():
        row = h["witnesses"][wl]
        assert row["halves"] == 2 and row["camera_spp_per_half"] == 64 and set(row["cases"]) == cases
        for name in cases:
            with np.load(results / "historical" / f"{wl}_{name}.npz") as z:
                assert all(np.isfinite(z[k]).all() for k in ("half0", "half1"))
    report = {"baseline_maps_bitwise": baseline_maps, "max_nonadaptive_ledger_closure": worst_closure,
              "validated": ["exact rough RNG", "adaptive per-entry bound and ledgers", "moved intrinsic reuse",
                            "absorption invalidation and zero source channel", "historical maps/frames/ROI evidence"]}
    print(json.dumps(report, indent=2))
    (results / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
