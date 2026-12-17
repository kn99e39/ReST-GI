"""Color-scale check on an existing CoFLO OpaqueK checkpoint and its original cohort."""

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/ecro_mch130"))
import opaque130 as O


def main():
    L = O.L
    L.configure()
    spec = json.loads(O.PROTOCOL.read_text())
    recipe = dict(spec["stageC0"], dev_banks=0)
    family = L.FAMILIES["LIGHT"]
    tag, name = family["tag"], family["cohort"]
    cohort = L.W.Cohort(tag, name, recipe, False)
    group = L.Group(cohort, [k for k, v in L.FAMILIES.items() if (v["tag"], v["cohort"]) == (tag, name)],
                    Path(spec["stageC1"]["c0_root"]), recipe["seed_base"])
    store = O.C1 / "checkpoints"
    sender = store / "E2P__FF__modular__1268101.pt"
    receiver = store / f"receiver_{tag}_{name}_F.pt"
    K, _ = O.OpaqueK.from_checkpoint(group, sender)
    saved = torch.load(receiver, map_location="cpu")
    rcv = L.load_params(L.Receiver(True, group.node_mass[True]).to(L.DEV), saved["params"]).eval()
    frozen = (L.digest(K.sender), L.digest(rcv))
    chain = O.OpaqueChain(group, K, rcv)
    _, index = group.items("LIGHT", ("held",))[0]
    e = group.inputs("LIGHT", [index], True)
    scale = e.new_tensor([1., .4, .2])
    b, prediction = chain.transport(e)
    edited_b, edited_prediction = chain.transport(e * scale)
    rgb_shape = (*prediction.shape[:-1], 7, 3)
    expected = (prediction.reshape(rgb_shape) * scale).reshape_as(prediction)
    old_b, old_response = b, prediction
    physical_target = torch.as_tensor(group.data["LIGHT"]["T"][index, 1], device=e.device).reshape_as(prediction)
    edited_physical = (physical_target.reshape(rgb_shape) * scale).reshape_as(prediction)
    assert frozen == (L.digest(K.sender), L.digest(rcv))

    def error(a, t):
        return float(torch.linalg.vector_norm(a - t) / torch.linalg.vector_norm(t).clamp_min(1e-30))

    out = dict(case="original E2P held point light; fixed position and geometry; RGB intensity edit", index=int(index),
               scale=scale.tolist(), checkpoint_sha256=O.sha_file(sender), receiver_sha256=O.sha_file(receiver),
               parameter_digests=list(frozen), input_shape=list(e.shape), outgoing_shape=list(b.shape),
               flight_shape=list(chain.project(chain.couple(old_b)).shape), terminal_shape=list(prediction.shape),
               outgoing_homogeneity=error(edited_b, b * scale), terminal_homogeneity=error(edited_prediction, expected),
               updated_vs_physical=error(edited_prediction, edited_physical),
               stale_vs_physical=error(old_response, edited_physical))
    path = ROOT / "results/coflo138/primary/stock_light_scale.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
