"""WL127A orchestrator (protocol127a.json). The process itself never touches the GPU; every GPU step is a subprocess, so a held
chain leaves the device free.

    python experiment127a.py ROOT PRIOR --phase A|B|C [--workers N] [--dataset-workers N]

A: authenticate WL127, fixtures, evaluation-predictor ladder (BMW27 then LR3), qualification decision, OWN diagnostics; ends in
   HOLD_BEFORE_TRAINING when training is eligible, else in a PRECISION / VALIDATION decision.
B: probe datasets (dataset127a), probe training (experiment127.train / queue / concurrent, unchanged), frozen gate
   (experiment127.gate, unchanged); ends in HOLD_BEFORE_FULL or FULL_TRAINING_INELIGIBLE.
C: full datasets, full training (experiment127.full_runs, unchanged), held-out render (render127a).
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FROZEN = (HERE.parent/"ecro_mis127").resolve()          # a symlink on the servers; siblings live beside the target
sys.path.insert(0, str(FROZEN))
import experiment127 as E  # noqa: E402  (numpy / stdlib only; no GPU import)

SCENES = ("bmw", "lr3")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def authenticate(root, prior, manifest):
    """Frozen code against FREEZE_6e0ad0be.sha256; WL127 evidence files against the LabServer69 copy manifest; WL127 verdict."""
    out = dict(frozen_code={}, evidence={}, verdict={})
    freeze = (prior.parent/"FREEZE_6e0ad0be.sha256").read_text().split("\n")
    for line in filter(None, freeze):
        digest, name = line.split()
        assert sha(FROZEN/name) == digest, name
        out["frozen_code"][name] = digest
    entries = {}
    for line in filter(None, Path(manifest).read_text().split("\n")):
        digest, name = line.split(None, 1)
        entries[name.strip()] = digest
    home = prior.parents[1]
    wanted = [p for p in prior.rglob("*") if p.is_file() and p.suffix in (".npz", ".json", ".xml", ".ply")]
    for p in sorted(wanted):
        key = str(p.relative_to(home))
        if key in entries:
            assert sha(p) == entries[key], key
            out["evidence"][key] = entries[key]
    for kind in SCENES:
        for name in [f"{kind}/pilot_panel{p:02d}/{a}_{r}.npz" for p in (0, 5) for a in ("nee", "mis") for r in range(4)] + \
                    [f"{kind}/pilot_panel{p:02d}/reference_{r}.npz" for p in (0, 5) for r in range(2)] + \
                    [f"{kind}/pilot.json", f"{kind}/physical_integral.json", f"qualification_{kind}.json", f"{kind}/scene.json"]:
            assert str((prior/name).relative_to(home)) in out["evidence"], name
        q = E.read(prior/f"qualification_{kind}.json")
        assert q["passed"], kind
        assert E.read(prior/kind/"physical_integral.json")["passed"], kind
    decision = E.read(prior/"decision.json")
    assert decision["outcome"] == "TRAINING_INELIGIBLE"
    out["verdict"] = decision
    E.save(root/"authentication.json", out)
    E.progress(root, f"AUTH ok frozen={len(out['frozen_code'])} evidence={len(out['evidence'])} WL127={decision['outcome']}")
    return out


def phase_a(root, prior, manifest, workers):
    logs = root/"logs"
    authenticate(root, prior, manifest)
    ladders = {}
    for kind in SCENES:
        if E.parsed(root/kind/"ladder.json") is None:
            E.progress(root, f"LADDER_START {kind} workers={workers}")
            E.run(logs/f"ladder_{kind}.log", HERE/"ladder127a.py", root, prior, kind, "--workers", workers)
        ladders[kind] = E.read(root/kind/"ladder.json")
        E.progress(root, f"LADDER_DONE {kind} predictor={ladders[kind]['predictor']} validation={ladders[kind]['validation']}")
    eligible = all(x["predictor"] == "PREDICTOR_QUALIFIED" and x["validation"] == "VALIDATION_QUALIFIED" for x in ladders.values())
    E.save(root/"qualification127a.json", dict(eligible=eligible, scenes={k: dict(predictor=v["predictor"], validation=v["validation"],
                                                                                  final_tier=v["final_tier"]) for k, v in ladders.items()}))
    for kind in SCENES:
        if E.parsed(root/kind/"own.json") is None:
            E.progress(root, f"OWN_START {kind}")
            E.run(logs/f"own_{kind}.log", HERE/"own127a.py", root, prior, kind)
        E.progress(root, f"OWN_DONE {kind} label={E.read(root/kind/'own.json')['label']}")
    if not eligible:
        stops = [v["predictor"] for v in ladders.values() if v["predictor"] != "PREDICTOR_QUALIFIED"]
        outcome = "PRECISION_UNRESOLVED" if stops else "VALIDATION_PRECISION_UNRESOLVED"
        E.save(root/"decision.json", dict(stage="evaluation predictor qualification", outcome=outcome,
                                          scenes={k: dict(predictor=v["predictor"], validation=v["validation"]) for k, v in ladders.items()}))
        E.progress(root, f"DECISION {outcome}")
        return outcome
    E.progress(root, "HOLD_BEFORE_TRAINING (release: launch phase B)")
    return "HOLD_BEFORE_TRAINING"


def phase_b(root, prior, dataset_workers):
    assert E.read(root/"qualification127a.json")["eligible"]
    logs = root/"logs"
    for kind in SCENES:
        E.progress(root, f"DATASET_START {kind} probe")
        E.run(logs/f"dataset_{kind}_probe.log", HERE/"dataset127a.py", root, prior, kind, "--workers", dataset_workers)
    E.progress(root, "PROBE_TRAINING_START")
    E.concurrent(*[(E.queue, root, kind, False, [(arm, seed) for seed in E.SEEDS for arm in E.ARMS]) for kind in SCENES])
    result = E.gate(root)
    E.save(root/"training_gate.json", result)
    E.progress(root, f"GATE passed={result['passed']}")
    if not result["passed"]:
        E.save(root/"decision.json", dict(stage="short probes", outcome="FULL_TRAINING_INELIGIBLE"))
        E.progress(root, "DECISION FULL_TRAINING_INELIGIBLE")
        return "FULL_TRAINING_INELIGIBLE"
    E.save(root/"full_plan.json", {kind: E.full_runs(result, kind) for kind in SCENES})
    E.progress(root, "HOLD_BEFORE_FULL (release: launch phase C)")
    return "HOLD_BEFORE_FULL"


def phase_c(root, prior, dataset_workers):
    gate = E.read(root/"training_gate.json")
    assert gate["passed"]
    plan = {kind: [tuple(x) for x in v] for kind, v in E.read(root/"full_plan.json").items()}
    logs = root/"logs"
    for kind in SCENES:
        arms = [a for a in E.ARMS if any(a == x for x, _ in plan[kind])]
        E.progress(root, f"DATASET_START {kind} full arms={','.join(arms)}")
        E.run(logs/f"dataset_{kind}_full.log", HERE/"dataset127a.py", root, prior, kind, "--full", "--arms", ",".join(arms),
              "--workers", dataset_workers)
    E.concurrent(*[(E.queue, root, kind, True, plan[kind]) for kind in SCENES])
    for kind in SCENES:
        E.progress(root, f"RENDER_START {kind}")
        E.run(logs/f"render_{kind}.log", HERE/"render127a.py", root, kind)
        E.progress(root, f"RENDER_DONE {kind}")
    E.save(root/"decision.json", dict(stage="held-out evaluation", outcome="FULL_TRAINING_EVALUATED", plan=plan))
    E.progress(root, "DECISION FULL_TRAINING_EVALUATED")
    return "FULL_TRAINING_EVALUATED"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("prior", type=Path)
    ap.add_argument("--phase", choices=("A", "B", "C"), required=True)
    ap.add_argument("--manifest", type=Path, help="sha256 manifest of the copied WL127 evidence (phase A)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dataset-workers", type=int, default=6)
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.phase == "A":
        print(phase_a(a.root, a.prior, a.manifest, a.workers))
    elif a.phase == "B":
        print(phase_b(a.root, a.prior, a.dataset_workers))
    else:
        print(phase_c(a.root, a.prior, a.dataset_workers))


if __name__ == "__main__":
    main()
