"""Full HD visibility pilot using a conservative test per receiver cell and emitter.

Finite segments use the box enclosing the receiver and the stationary area light.
An overlapping mover, a moving light or an unbounded emitter keeps tracing.
Stationary occlusion still uses the previous empirical Source State labels.
Compare tracing, the old per-ray fused guard, and cached compact/enqueue modes.
"""

import argparse
from pathlib import Path

import deferred_visibility as deferred
import emitter_guide as lib
import torch
from state_camera_trials import MIN_OBSERVATIONS, SIDE

MODES = ("native", "fused", "cached_compact", "cached_enqueue")


def queue_program(folder, lights):
    from coflo.physical.cuda_kernel import Program, _whole
    from coflo.rendering.kernel_camera import SOURCE

    code = _whole(SOURCE, set())
    code = lib.replace_once(code, "struct View {", "struct View {\n    const int *cell_visibility;")
    anchor = "        // the read point: its record, and the light that the chains bring there\n"
    begin = code.index(anchor) + len(anchor)
    end = code.index("            records.pixel[slot] = int(at);", begin)
    address = code[begin:end].replace("            atlas::Spot a;\n            const size_t slot = size_t(row);\n            bool known =", "            known =", 1)
    address = address.replace("        if (row < records.room) {", "        atlas::Spot a;\n        bool known = false;\n        if (row < records.room) {", 1)
    address += """        }
        const int *prediction = nullptr;
        if (known && view.cell_visibility && apart) {
            const int u = between(int(a.q[0] * CELL_SIDE), 0, CELL_SIDE - 1);
            const int v = between(int(a.q[1] * CELL_SIDE), 0, CELL_SIDE - 1);
            prediction = view.cell_visibility + ((size_t(a.patch) * CELL_SIDE + u) * CELL_SIDE + v) * LIGHTS_PER_CELL;
        }
"""
    code = code[:begin] + "        if (row < records.room) {\n            const size_t slot = size_t(row);\n" + code[end:]
    loop = "        for (int k = 0, many = asks;"
    code = lib.replace_once(code, loop, address + loop)
    code = lib.replace_once(code, "                if (f[0] + f[1] + f[2] > 0) wait(waiting, x, lit.d, lit.distance, int(at), beta, (shared ? share(many * lit.pdf, ways * other) : 1_r) / (many * lit.pdf), f);", """                if (f[0] + f[1] + f[2] > 0) {
                    const int label = prediction && lit.light >= 0 && lit.light < LIGHTS_PER_CELL ? prediction[lit.light] : 0;
                    const real weight = (shared ? share(many * lit.pdf, ways * other) : 1_r) / (many * lit.pdf);
                    if (!label) wait(waiting, x, lit.d, lit.distance, int(at), beta, weight, f);
                    else if (label == 1) {
                        const float light[3] = {float(beta[0] * weight * f[0]), float(beta[1] * weight * f[1]), float(beta[2] * weight * f[2])};
                        if (isfinite(light[0]) && isfinite(light[1]) && isfinite(light[2])) add(sums.direct + 3 * size_t(at), light);
                    }
                }""")
    helpers = Path(__file__).with_suffix(".cuh").read_text(encoding="utf8")
    return Program(lib.write_overlay(folder / "cached_visibility.cu", code + "\n" + helpers),
                   SKY=1, WAYS=2, CELL_SIDE=SIDE, LIGHTS_PER_CELL=lights)


def receiver_bounds(carrier, standing):
    """World intervals for the existing State cells. Mesh cells use their enclosing atlas patch."""
    dev = carrier.device
    lo = torch.full((carrier.NP, SIDE * SIDE, 3), torch.inf, dtype=torch.float64, device=dev)
    hi = torch.full_like(lo, -torch.inf)
    axis = torch.arange(SIDE, dtype=torch.float64, device=dev)
    base_uv = torch.cartesian_prod(axis, axis)
    offsets = torch.cartesian_prod(axis[:2], axis[:2])
    uv = ((base_uv[:, None] + offsets) / SIDE).reshape(-1, 2)
    for face, (surface, kind, origin, u, v, nu, nv) in enumerate(carrier._faces):
        if not standing[surface]:
            continue
        start, stop = carrier.face_base[face:face + 2]
        if kind == "rect":
            patch = torch.arange(nu * nv, device=dev)
            base = torch.stack((patch % nu, patch // nu), dim=-1)
            coords = (base[:, None, :] + uv) / uv.new_tensor([nu, nv])
            point = origin + coords[..., :1] * u + coords[..., 1:] * v
            point = carrier._to_world(surface, point).reshape(-1, SIDE * SIDE, 4, 3)
            lo[start:stop], hi[start:stop] = point.amin(2), point.amax(2)
        elif kind == "mesh":
            chart, pose, _ = carrier._rest(surface)
            if getattr(chart, "t_lift", None) is None:
                continue
            whole = chart.t_lift @ pose[:3, :3].T + pose[:3, 3]
            patch = torch.arange(chart.G, device=dev).repeat_interleave(chart.p_cnt, output_size=len(whole))
            lower = torch.full_like(lo[start:start + chart.G, 0], torch.inf)
            upper = torch.full_like(lower, -torch.inf)
            index = patch[:, None].expand(-1, 3)
            lower.scatter_reduce_(0, index, whole.amin(1), reduce="amin")
            upper.scatter_reduce_(0, index, whole.amax(1), reduce="amax")
            lo[start:start + chart.G], hi[start:start + chart.G] = lower[:, None], upper[:, None]
            if chart.two_sided:
                lo[start + chart.G:stop], hi[start + chart.G:stop] = lower[:, None], upper[:, None]
    return lo, hi


def bundle_bounds(tracer, carrier, standing):
    from coflo.physical.scene_kernel import LIGHT, LIGHTS

    area = LIGHTS.index("area")
    standing_surface = [False] * len(carrier.specs)
    for shape, surface in tracer._on_carrier:
        standing_surface[surface] = standing[shape]
    lo, hi = receiver_bounds(carrier, standing_surface)
    lower, upper = [], []
    # Receiver origin offset and float rounding in the ray and bounds.
    pad = 1e-3 * (1 + torch.maximum(lo.abs(), hi.abs()).amax(-1, keepdim=True))
    valid = (lo <= hi).all(-1, keepdim=True)
    for row in tracer._lamps:
        shape = int(row[LIGHT.index("shape")])
        if int(row[LIGHT.index("kind")]) != area or not standing[shape]:
            lower.append(torch.full_like(lo, torch.inf))
            upper.append(torch.full_like(hi, -torch.inf))
            continue
        points = tracer._part(shape)[0].to(torch.float64)
        pose = points.new_tensor(tracer._poses[shape])
        points = points @ pose[:, :3].T + pose[:, 3]
        margin = 1e-3 * (1 + points.abs().amax())
        lower.append(torch.where(valid, torch.minimum(lo - pad, points.amin(0) - margin), torch.inf))
        upper.append(torch.where(valid, torch.maximum(hi + pad, points.amax(0) + margin), -torch.inf))
    return torch.cat((torch.stack(lower, dim=2), torch.stack(upper, dim=2)), dim=-1).float().contiguous()


class CachedVisibility(deferred.DeferredVisibility):
    def __init__(self, renderer, folder):
        super().__init__(renderer, folder)
        if self.lights != len(renderer.tracer._lamps):
            raise RuntimeError("Source and camera emitter indices do not align")
        self.enqueue = queue_program(folder, self.lights)
        self.bundles = self.standing = self.cached = self.raw_labels = None
        self.build_events = ()
        normal_struct = self.enqueue.struct

        def fields(name, **values):
            if name == "View":
                values.update(cell_visibility=self.cached)
            return normal_struct(name, **values)

        self.enqueue.struct = fields

    def capture(self, kept, kinds, seed, light, rays, lamps):
        if kept.points is self.points and light == 1:
            self.raw_labels = None
        return super().capture(kept, kinds, seed, light, rays, lamps)

    def prepare(self, mode):
        self.build_events = ()
        if mode in ("native", "fused"):
            self.labels = self.raw_labels
            super().prepare(mode)
            self.raw_labels = self.labels
            return

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        if self.raw_labels is None:
            enough = self.observed >= MIN_OBSERVATIONS
            self.raw_labels = torch.where(enough & (self.visible == self.observed), 1,
                                          torch.where(enough & (self.visible == 0), 2, 0)).to(torch.int32)
        tracer = self.renderer.tracer
        standing = tuple(k not in tracer.loose for k in range(len(tracer.shape_ids)))
        if standing != self.standing:
            self.bundles = bundle_bounds(tracer, self.renderer.carrier, standing)
            self.standing = standing
        movers = torch.as_tensor(tracer.moving_boxes(), dtype=torch.float32, device="cuda")
        self.cached = torch.empty_like(self.raw_labels)
        self.enqueue.cache_visibility(self.cached.numel(), self.raw_labels, self.bundles, movers, len(movers), self.cached)
        end.record()
        self.build_events = start, end
        self.labels, self.box = self.cached, None
        self.renderer._camera = self.camera_with_tags if mode == "cached_compact" else self.camera_for_enqueue

    def camera_for_enqueue(self, view, chains):
        camera = self.native_camera(view, chains)
        camera.program = self.enqueue
        return camera

    def image(self, mode, seed):
        return super().image({"cached_compact": "compact", "cached_enqueue": "tag"}.get(mode, mode), seed)

    def timing_broken_down(self, mode):
        row = super().timing_broken_down({"cached_compact": "compact", "cached_enqueue": "tag"}.get(mode, mode))
        row["build_cache_ms"] = self.build_events[0].elapsed_time(self.build_events[1]) if self.build_events else 0.
        row["eligible_cells"] = int(torch.count_nonzero(self.cached)) if self.build_events else None
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    deferred.run(args, pilot_type=CachedVisibility, modes=MODES,
                 image_checks=(("cached_compact", "cached_enqueue"),),
                 image_comparisons=(("native", "cached_compact"),),
                 quality_modes=MODES, audit_mode="cached_compact")
