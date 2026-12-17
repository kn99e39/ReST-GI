"""Device and validation consumers of the existing FP64 optical frame."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch

from scope135b import CA, O, SEED, W, WA, execution, frame, replacement
from candidate import CAMERA


def export(value):
    return value.detach().cpu().numpy()


def device_camera():
    # CAMERA already contains the process-local WL134C compaction and dynamically
    # dispatches the current WL135A scheduler and exterior continuation.
    source = "\n".join(CAMERA.__wl134c_source__)
    start = source.index("    out = {'emit'")
    stop = source.index("    return out", start)
    header = source[start:stop]
    resident = header.replace(".cpu().numpy()", "").replace("v.tolist()", "v")
    # A support failure should be explicit if the retained source contract changes.
    assert header.count(".cpu().numpy()") == 5 and header.count("v.tolist()") == 1
    ns = dict(CAMERA.__globals__)
    exec(compile(source[:start] + resident + source[stop:], "<WL135B device camera export>", "exec"), ns)
    return ns["camera_half"]


DEVICE_CAMERA = device_camera()
DEVICE_ROOM = replacement(CA.opt_readout_ml, (
    (".permute(1, 2, 0, 3).cpu().numpy()", ".permute(1, 2, 0, 3)"),
    ("clsmap.view(res, res, 4).cpu().numpy(), pmap.view(res, res, 3).cpu().numpy()",
     "clsmap.view(res, res, 4), pmap.view(res, res, 3)"),
))


@dataclass
class Frame:
    """Own every downstream component until explicit host validation."""

    arrays: dict
    native_host: np.ndarray
    room_aux: tuple

    def validation(self):
        # Match original internal materialization as well as its public output.
        # The room-first helper always emitted these arrays. The frame discards them.
        for unused in self.room_aux:
            export(unused)
        return {k: self.native_host if k == "native_room" and self.native_host is not None else export(v)
                for k, v in self.arrays.items()}


def assemble(native, room, excursion, clsmap, pmap):
    tagged = excursion["cam"][O.ARM_CAM]
    emit = excursion["emit"]
    fix, bounce = (room[O.ARM_MAP][key] for key in ("fix", "bounce"))
    # Native remains the original FP64 chunk accumulator from Dr.Jit/NumPy.
    n = torch.from_numpy(native).to(tagged.device)
    receiver = fix.sum(2) + bounce.sum(2)
    optical = tagged.sum(2)
    high = receiver + optical
    raw = (n[..., 3, :] + receiver + emit) + optical
    return Frame({"camera_tagged": tagged, "coverage": excursion["cover"], "distance": excursion["t0_len"],
                  "room_fraction": excursion["t0_room_frac"], "truncated": excursion["truncated"][O.ARM_CAM],
                  "native_room": n, "room_fix": fix, "room_bounce": bounce, "optical_HIGH": high, "RAW": raw,
                  "emit": emit}, native, (clsmap, pmap))


@contextmanager
def exterior(enabled):
    if enabled:
        from continuation import continuation

        with patch.object(CA, "continuation", continuation):
            yield
    else:
        yield


def evaluate(r, arm, view, cfg, boundary):
    full_frame = boundary != "camera"
    use_f, use_e = "F" in arm, "E" in arm
    if not use_f or not full_frame:
        with exterior(use_e):
            value = frame(r, "S", view, cfg, full_frame)
        if boundary == "resident":
            return Frame({k: torch.from_numpy(v).to(CA.DEV) for k, v in value.items()}, value["native_room"], ())
        return value

    ctx, irradiance, _ = r.context[view]
    ordered = r.scene.pl.dom.alpha == 0
    with execution("S"), exterior(use_e), patch.object(CA, "camera_half", DEVICE_CAMERA):
        size = cfg["res"]
        native, _ = W.render_n_split(ctx, cfg["spp_n"], SEED, chunk=O.R.chunk_for(size, O.R.N_CHUNK))
        room, clsmap, pmap = DEVICE_ROOM(r.scene.pl, view, size, {O.ARM_MAP: irradiance},
                                        cfg["opt_spp1"], cfg["opt_spp2"], SEED+1)
        camera = WA.camera(r.scene, ctx, view, cfg, SEED+2, r.model, irradiance, ordered)
        output = assemble(native, room, camera, clsmap, pmap)
    return output if boundary == "resident" else output.validation()
