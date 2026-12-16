"""Direct discrete-address qualification on historical exit rows and optical seams."""

import argparse
import math
import os
from pathlib import Path

import torch

from bench import locked
from diagnose import Captured
from runtime import C, O, Binding, Workload, digest, parity, select_batch, snapshot


def max_abs(left, right):
    return float((left - right).abs().max()) if left.numel() else 0.0


def boundary_audit(bound, records):
    ports = bound.ports
    report = {"rows": 0, "bad_patch": 0, "bad_bin": 0, "bad_flux_rgb": [0.0] * 3,
              "coordinate_max_abs": 0.0, "frame_max_abs": 0.0, "frame_exact_rows": 0, "coordinates_checked": 0,
              "zero_flux_rows": 0, "examples": []}
    for order, (position, face, direction, flux, side) in enumerate(records):
        old_patch, u, v = ports.locate(position, face)
        old_t, old_b, old_n = ports.frame(position, face, old_patch)
        old_bin = ports.dir_coords(direction, old_t, old_b, old_n, side)[0]
        patch, t, b, n, valid, (cu, cv, q_present) = bound.frame(position, face)
        bn = bound.angular(direction, t, b, n, side)
        pd = (old_patch != patch) | ~valid
        ad = old_bin != bn
        bad = pd | ad
        report["rows"] += len(position)
        report["bad_patch"] += int(pd.sum())
        report["bad_bin"] += int(ad.sum())
        report["coordinates_checked"] += int(q_present.sum())
        report["coordinate_max_abs"] = max(report["coordinate_max_abs"], max_abs(u[q_present], cu[q_present]),
                                             max_abs(v[q_present], cv[q_present]))
        report["frame_max_abs"] = max(report["frame_max_abs"], max_abs(old_t, t), max_abs(old_b, b), max_abs(old_n, n))
        report["frame_exact_rows"] += int(((old_t == t).all(1) & (old_b == b).all(1) & (old_n == n).all(1)).sum())
        report["zero_flux_rows"] += int((flux == 0).all(1).sum())
        report["bad_flux_rgb"] = [a + b for a, b in zip(report["bad_flux_rgb"], flux[bad].abs().sum(0).tolist())]
        for i in bad.nonzero().flatten()[:max(0, 20 - len(report["examples"]))].tolist():
            report["examples"].append({"order": order, "face": int(face[i]), "position": position[i].tolist(),
                                       "direction": direction[i].tolist(), "flux": flux[i].tolist(), "side": side,
                                       "old_patch": int(old_patch[i]), "new_patch": int(patch[i]),
                                       "old_bin": int(old_bin[i]), "new_bin": int(bn[i])})
    return report


def seams(ports):
    device, dt = ports.dom.sigma_a.device, ports.dom.sigma_a.dtype
    cuts = torch.tensor([0.0, 1e-14, .125, .25 - 1e-14, .25, .25 + 1e-14, .5, .75, 1 - 1e-14, 1.0],
                        device=device, dtype=dt)
    uu, vv = [v.flatten() for v in torch.meshgrid(cuts, cuts, indexing="ij")]
    selected = range(len(ports.faces)) if len(ports.faces) < 16 else (0, 1, 2, 3, 4, len(ports.faces) // 2, len(ports.faces) - 1)
    p = torch.cat([ports.faces[i].point(uu, vv) for i in selected])
    f = torch.tensor(list(selected), device=device).repeat_interleave(len(uu))
    valid = torch.isfinite(ports.dom.normal(p, f)).all(1)
    p, f = p[valid], f[valid]
    trace = []
    patch = ports.locate(p, f)[0]
    t, b, n = ports.frame(p, f, patch)
    for side in (-1, 1):
        frames = []
        for elev, az in ((0.0, 0), (.25, 1), (.5, 5), (.75, 11), (1.0, 15), (.25 - 1e-14, 8), (.25 + 1e-14, 8)):
            angle = -math.pi + 2 * math.pi * az / O.K.P.NPHI
            direction = side * elev * n + math.sqrt(1 - elev * elev) * (math.cos(angle) * t + side * math.sin(angle) * b)
            frames.append(direction)
        directions = torch.cat(frames + [torch.zeros_like(p)])
        trace.append((p.repeat(8, 1), f.repeat(8), directions, torch.zeros_like(directions), side))
    return trace


def records(example):
    captured = example.run(Captured)
    values = [(args[2], kw["face"], args[3], args[4], +1) for args, kw in captured[1].rows]
    return captured, values


def boundary_tests(out):
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"revision": C.git_head(), "cases": {}}
    for label in ("sphere_bounce", "prism_fix", "lens_fix"):
        example = select_batch(locked(label), 16384)
        candidate = Binding(example.scene, "B")
        captured, inputs = records(example)
        ledger, audit, _, rng = captured
        invalid = candidate.boundary.address(inputs[0][0][:2], torch.tensor([-1, len(candidate.boundary.metadata)],
                                              device=O.DEV), inputs[0][2][:2], +1)
        report["cases"][label] = {"workload": example.identity, "descriptor": candidate.resident(),
                                  "original_ledger": ledger.report(), "branch_visits": len(audit.rows),
                                  "ordered_input_hash": digest([t for item in inputs for t in item[:-1]]),
                                  "rng_hash": digest([rng.get_state()]),
                                  "real": boundary_audit(candidate.boundary, inputs),
                                  "seams": boundary_audit(candidate.boundary, seams(example.scene.pl.ports)),
                                  "invalid_face_rejected": all((t == -1).all().item() for t in invalid)}
        print(label, {k: (v["rows"], v["bad_patch"], v["bad_bin"]) for k, v in report["cases"][label].items()
                      if k in ("real", "seams")}, flush=True)
        C.jdump(report, out)
    report["complete"] = True
    C.jdump(report, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.no_grad():
        boundary_tests(args.output)
    C.flush_profiler()
    os._exit(0)
