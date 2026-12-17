"""Focused semantic and memory-equivalence checks for the implemented transport."""

import json

import numpy as np
import torch

from capacity137 import direction_witness
from compose import D01
from ports import DEVICE, FrozenResponse, LambertMomentControl, angular_mean_flux, ordered_inputs, sender
from run137 import OUT, at_nodes, file_sha


def rel(a, b):
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


@torch.no_grad()
def main():
    s = D01("SPH", res=24)
    c = s.carrier
    E = s.source(32, 1371223)
    F, _, opt = s.optical_flight(16384, 1371227)
    checkpoint = OUT / "opaque.pt"
    model = sender()
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    response = FrozenResponse(c, model.eval())
    ids = np.array([0, 250, 1023, 2136, 3135])
    inp = ordered_inputs(E)[::32].float()
    full = model(inp)
    replay = at_nodes(model, inp, ids)
    sample_error = rel(replay, full[:, :, ids])
    assert sample_error < 1e-5
    output = response(E)
    chunk_error = rel(response(E, chunk=11), output)
    assert chunk_error < 1e-5
    superposition = rel(response(E + F), output + response(F))
    assert superposition < 1e-5
    control = LambertMomentControl(c)
    desired = (E.view(c.n, -1, 3).sum(1) * c.area[:, None] * c.rho).sum(0)
    flux = angular_mean_flux(control(E), c)
    torch.testing.assert_close(flux, desired, rtol=1e-7, atol=1e-10)
    bank = s.relation(8, 1371231)
    transfer = rel(s.fly(output + response(F), bank), s.fly(output, bank) + s.fly(response(F), bank))
    assert transfer < 1e-5
    out_flux = angular_mean_flux(output, c)
    report = dict(operator_node_subsetting_l2=sample_error, patch_chunking_l2=chunk_error,
                  opaque_superposition_l2=superposition, coupling_superposition_l2=transfer,
                  physical_diffuse_flux_closure_l2=rel(flux, desired),
                  learned_flux_ratio_to_diffuse=(out_flux / desired).tolist(),
                  direction_collision=direction_witness(c, 66), optical_flux=opt,
                  model_sha256=file_sha(checkpoint))
    (OUT / "checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
