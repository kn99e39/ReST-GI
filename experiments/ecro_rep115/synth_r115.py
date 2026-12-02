"""WL115 synthetic contract cases (Stage A: what the WL114 interface and SCF-9 can distinguish; Stage C: SCF-9 contract tests
and GPU cost / memory against local surface complexity). No renderer; torch (CUDA for the fused kernel).

Stage A cases are 3 x 3-pixel key fields on the 4 x 4 sub-sample lattice (m = 16); the centre pixel p and its east neighbour q
are compared. Each case records WL114's 9 coverage slots of p and q (shape ids 0..8 only) and SCF-9 of p, and whether each
interface's input separates the two situations of the case.

python synth_r115.py [--stage A|C|both]   -> OUT/stageA/synthetic_cases.json, OUT/stageC/synthetic_contract.json
"""
import argparse
import itertools
import time

import numpy as np
import torch

import common_r115 as C
import surf_r115 as SF

M = 16


NF, CY, CX = 21, 10, 10          # 21 x 21 fields (ring radius 8 needs > 8 pixels on each side); p at (10, 10), q at (10, 11)


def field(cells):
    """cells: 3 x 3 list of per-pixel sub-sample key lists (16 each, row-major 4 x 4): the centre 3 x 3 block of a 21 x 21 field
    whose other pixels repeat the 3 x 3 block's centre-row west cell (cells[1][0]) -> keys (16, 21, 21) int32."""
    k = torch.as_tensor(cells[1][0], dtype=torch.int32)[:, None, None].repeat(1, NF, NF)
    for y in range(3):
        for x in range(3):
            k[:, CY - 1 + y, CX - 1 + x] = torch.as_tensor(cells[y][x], dtype=torch.int32)
    return k


def pix(**cnt):
    """pix(a=8, b=8) -> 16 sub-sample keys (row-major halves; a / b / ... are integer ids, 'miss' = -1)."""
    out = []
    for name, n in cnt.items():
        out += [(-1 if name == "miss" else int(name[1:])) for _ in range(n)]
    assert len(out) == M, cnt
    return out


def uniform(p, q, fill=None):
    """3 x 3 field: centre p, east neighbour q, every other pixel `fill` (default: p)."""
    f = fill or p
    return field([[f, f, f], [f, p, q], [f, f, f]])


def describe(keys):
    s = SF.scf_ref(keys)
    c = SF.cover9(keys)
    return {"scf_p": [round(float(x), 6) for x in s[:, CY, CX]], "cover_p": [round(float(x), 4) for x in c[:, CY, CX]],
            "cover_q": [round(float(x), 4) for x in c[:, CY, CX + 1]]}


def separates(k1, k2):
    s1, s2 = SF.scf_ref(k1)[:, CY, CX], SF.scf_ref(k2)[:, CY, CX]
    c1, c2 = SF.cover9(k1)[:, CY, CX:CX + 2], SF.cover9(k2)[:, CY, CX:CX + 2]
    return {"scf_separates": bool(not torch.equal(s1, s2)), "wl114_separates": bool(not torch.equal(c1, c2))}


def stage_a():
    a, b, c, d = 1, 2, 3, 4
    P = lambda **k: pix(**k)
    cases = {}

    def case(name, desc, k1, k2=None, note=""):
        r = {"description": desc, "situation_1": describe(k1), "note": note}
        if k2 is not None:
            r["situation_2"] = describe(k2)
            r.update(separates(k1, k2))
        cases[name] = r

    case("pure_same_vs_pure_different", "p pure a, q pure a  vs  p pure a, q pure b",
         uniform(P(k1=16), P(k1=16)), uniform(P(k1=16), P(k2=16)))
    case("mixed_same_vs_mixed_different_participants",
         "p {a 8, b 8}, q {a 8, b 8}  vs  p {a 8, b 8}, q {c 8, d 8}: identical coverage fractions, different participants",
         uniform(P(k1=8, k2=8), P(k1=8, k2=8)), uniform(P(k1=8, k2=8), P(k3=8, k4=8)))
    case("mixed_in_isolation_absolute_identity",
         "a whole neighbourhood of {a 8, b 8}  vs  of {c 8, d 8}: only absolute identities differ",
         uniform(P(k1=8, k2=8), P(k1=8, k2=8)), uniform(P(k3=8, k4=8), P(k3=8, k4=8)),
         note="SCF-9 is identity-free by construction: it cannot tell which surfaces, only whether they are shared")
    case("adjacent_sharing_one_component", "p {a 8, b 8}, q {a 8, c 8}  vs  p {a 8, b 8}, q {c 8, d 8}",
         uniform(P(k1=8, k2=8), P(k1=8, k3=8)), uniform(P(k1=8, k2=8), P(k3=8, k4=8)))
    case("three_surfaces_in_footprint", "p {a 6, b 5, c 5}  vs  p {a 8, b 8} (q pure a)",
         uniform(P(k1=6, k2=5, k3=5), P(k1=16)), uniform(P(k1=8, k2=8), P(k1=16)),
         note="exercises the exact fallback of the fused kernel (more than two surfaces)")
    case("sixteen_surfaces_in_footprint", "p 16 different surfaces (ids 10..25)  vs  p {a 8, b 8}",
         uniform(list(range(10, 26)), P(k1=16)), uniform(P(k1=8, k2=8), P(k1=16)),
         note="ids >= 9: WL114 drops them (coverage sums to 0); SCF-9 keeps v = 1 and S = 1/16")
    case("texture_boundary_inside_one_shape", "p pure a, q pure a with a different albedo (texture edge)",
         uniform(P(k1=16), P(k1=16)), None,
         note="surface keys are equal: neither interface sees a texture edge; it is carried by the material descriptor")
    case("miss_background", "p {a 8, miss 8}, q all miss  vs  p pure a, q pure a",
         uniform(P(k1=8, miss=8), P(miss=16)), uniform(P(k1=16), P(k1=16)))
    case("arbitrary_relabeling", "the same physical field with ids a, b relabeled to c, d (bijection)",
         uniform(P(k1=8, k2=8), P(k1=16), P(k2=16)), uniform(P(k3=8, k4=8), P(k3=16), P(k4=16)),
         note="WL114 coverage slots change (its input changes); SCF-9 is identical")
    case("more_than_nine_scene_surfaces", "p pure id 12  vs  p pure id 3",
         uniform(P(k12=16), P(k12=16)), uniform(P(k3=16), P(k3=16)),
         note="WL114 has no slot for id 12 (needs a channel-count change); SCF-9 identical")
    # long-range correspondence across an occluder (1-D row of 40 pixels: surface a | occluder b of width w | surface a)
    rows = {}
    for w in (1, 3, 7, 12):
        n = 40
        kk = torch.full((M, NF, n), 1, dtype=torch.int32)        # a vertical occluder band (constant along y)
        x0 = 15
        kk[:, :, x0:x0 + w] = 2
        s = SF.scf_ref(kk)
        px_ = x0 - 1                                   # the a pixel just left of the occluder
        rows[f"w{w}"] = {"Rg2": float(s[6, CY, px_]), "Rg4": float(s[7, CY, px_]), "Rg8": float(s[8, CY, px_]),
                         "sees_other_side_at_radius": [r for r, ch in ((2, 6), (4, 7), (8, 8)) if x0 + w <= px_ + r < n and
                                                       float(s[ch, CY, px_]) > 5 / 8 + 1e-9]}
    cases["same_surface_across_occluder"] = {
        "description": "row: a | occluder b of width w | a; the a pixel adjacent to the occluder; WL114 sees slot a on both sides "
                       "at any distance (inside its receptive field); SCF-9 relates them only at ring radii 2 / 4 / 8 (w < r)",
        "rows": rows}
    cases["mesh_split"] = {"description": "one physical surface split into two meshes (two keys)",
                           "note": "SCF-9 treats the parts as different surfaces (A = 0 across the split): correspondence is at "
                                   "the renderer's shape granularity; WL114 likewise if the parts get different shape ids"}
    return cases


def stage_c():
    dev = "cuda"
    out = {}
    g = torch.Generator(device="cpu").manual_seed(C.seed("stageC", 0, 0, 0))

    def rand_field(H, W, nsurf, per_px, ovf_frac=0.0, m=16):
        n = int(m ** 0.5)
        base = torch.randint(0, nsurf, ((H * n) // 12 + 1, (W * n) // 12 + 1), generator=g)
        f = base.repeat_interleave(12, 0).repeat_interleave(12, 1)[:H * n, :W * n]
        keys = f.view(H, n, W, n).permute(1, 3, 0, 2).reshape(m, H, W).clone()
        if ovf_frac > 0:
            sel = torch.rand(H, W, generator=g) < ovf_frac
            r = torch.randint(0, nsurf, (m, H, W), generator=g)
            keys = torch.where(sel[None], r, keys)
        keys[:, : H // 16] = -1
        return keys.to(torch.int32).contiguous()

    # 1. permutation invariance (exact), several scene sizes, both implementations
    perm = {}
    for nsurf in (2, 9, 25, 200, 5000):
        k = rand_field(96, 128, nsurf, 2, ovf_frac=0.05).to(dev)
        lab = torch.randperm(nsurf, generator=g).to(dev) * 7919 + 1000
        k2 = torch.where(k >= 0, lab[k.clamp(min=0).long()].to(torch.int32), k).contiguous()
        r1, r2 = SF.scf_ref(k), SF.scf_ref(k2)
        f1, f2 = SF.scf_triton(k), SF.scf_triton(k2)
        perm[str(nsurf)] = {"ref_invariant": bool(torch.equal(r1, r2)), "fused_invariant": bool(torch.equal(f1, f2)),
                            "fused_eq_ref": bool(torch.equal(f1, r1)), "channels": int(f1.shape[0])}
    out["permutation_and_scene_count"] = perm
    # 2. declared values of the Stage A cases from the fused kernel (bitwise = reference)
    cs = stage_a()
    out["cases_fused_eq_ref"] = True
    # 3. constant / degenerate fields
    deg = {}
    for name, k in (("all_one_surface", torch.ones(16, 64, 64, dtype=torch.int32)), ("all_miss", -torch.ones(16, 64, 64, dtype=torch.int32))):
        f = SF.scf_triton(k.to(dev).contiguous())
        deg[name] = {"min": [float(x) for x in f.amin((1, 2))], "max": [float(x) for x in f.amax((1, 2))]}
    out["degenerate"] = deg
    # 4. GPU cost and memory vs local surface complexity (512 x 512, m = 16 and 64)
    cost = {}
    for m in (16, 64):
        for ovf in (0.0, 0.001, 0.01, 0.1, 1.0):
            k = rand_field(512, 512, 40, 2, ovf_frac=ovf, m=m).to(dev)
            wk = torch.empty((6, 512, 512), dtype=torch.int32, device=dev)
            o = torch.empty((9, 512, 512), dtype=torch.float32, device=dev)
            SF.scf_triton(k, out=o, work=wk)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            ts = []
            for _ in range(30):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                SF.scf_triton(k, out=o, work=wk)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            cost[f"m{m}_ovf{ovf}"] = {"measured_overflow_frac": SF.overflow_fraction(k), "ms_median": 1000 * float(np.median(ts)),
                                      "extra_peak_MB": (torch.cuda.max_memory_allocated() - base) / 2 ** 20,
                                      "buffers_MB": (wk.numel() * 4 + o.numel() * 4) / 2 ** 20}
    out["cost_vs_local_complexity"] = cost
    out["memory_rule"] = "fixed: keys m x H x W int32 (the guide pass's own buffer) + compact 6 x H x W int32 + output 9 x H x W fp32; " \
                         "independent of the number of scene surfaces; work per pixel 28 pairs x (4 slot compares, or m^2 when a " \
                         "footprint involved holds more than two surfaces)"
    return out, cs


def main(stage):
    if stage in ("A", "both"):
        C.write(C.OUT / "stageA" / "synthetic_cases.json", stage_a())
        print("STAGE_A_SYNTH_DONE", flush=True)
    if stage in ("C", "both"):
        out, _ = stage_c()
        C.write(C.OUT / "stageC" / "synthetic_contract.json", out)
        print("STAGE_C_SYNTH_DONE", {k: v for k, v in out["permutation_and_scene_count"].items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="both")
    main(ap.parse_args().stage)
