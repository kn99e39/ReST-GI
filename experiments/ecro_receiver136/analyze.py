"""Projection and held-out comparisons for the WL136 first-vertex estimand."""

import argparse
import json
import numpy as np
from scipy import ndimage
from scipy.optimize import nnls
import torch

from capture import BASE, C, CELL, CONFIGS, DEV, H, O, OUT, P, ROOT, W, sha, to_np

S = 9
NB = O.NB
RES = 128
UNITS = BASE / "eval/d01/units"
DELIVER = ROOT / "evaluation/136"
ARMS = {
    "D2P": "D2P", "D2": "D2_h2_s13211", "D3a": "D3_h2_s13211",
    "D3b": "D3_h2_s13212", "D3S": "D3S_scalar_s13211",
    "D4Q": "D4Q_h2_s13211", "D4R": "D4R_h2_s13211",
}


def npz(path):
    with np.load(path) as z:
        return dict(z)


def norm(a):
    return float(np.linalg.norm(a.ravel()))


def relative(a, b):
    return norm(a - b) / max(norm(b), 1e-200)


def hist_error(a, b, mask):
    a, b = a[:, mask], b[:, mask]
    noise = a.var(0, ddof=1).sum() / len(a) + b.var(0, ddof=1).sum() / len(b)
    delta = a.mean(0) - b.mean(0)
    ref = np.square(b.mean(0)).sum()
    return [float((np.square(delta).sum() - noise) / ref), float(noise / ref)]


def field_metrics(x, anchor, mask):
    """Unweighted RGB linear field with equal cell area or equal raster weights."""
    a, b = x.mean(-1), anchor.mean(-1)
    pa, pb = np.maximum(a[mask], 0), np.maximum(b[mask], 0)
    pa = pa / max(pa.sum(), 1e-200)
    pb = pb / max(pb.sum(), 1e-200)
    pts = np.column_stack(np.nonzero(mask))
    ca, cb = pa @ pts, pb @ pts
    ea = pa @ np.square(pts - ca)
    eb = pb @ np.square(pts - cb)
    return dict(rel_l2=relative(x[mask], anchor[mask]), energy=float(a[mask].sum() / b[mask].sum()),
                peak=float(a[mask].max() / b[mask].max()), signed_mean=float((a - b)[mask].mean()),
                shape_overlap=float(np.minimum(pa, pb).sum()), centroid_error_cells=norm(ca - cb),
                rms_extent_cells=np.sqrt(ea).tolist(), ref_rms_extent_cells=np.sqrt(eb).tolist(),
                centroid=ca.tolist())


def jumps(x, ref, pid, roi):
    rows = {}
    for label, by in [("within", False), ("across", True)]:
        dx, dr = [], []
        for ax in (0, 1):
            p0, p1 = [np.take(pid, range(start, pid.shape[ax] - 1 + start), ax) for start in (0, 1)]
            same = (p0 != p1) if by else (p0 == p1)
            q0, q1 = [np.take(roi, range(start, roi.shape[ax] - 1 + start), ax) for start in (0, 1)]
            use = same & q0 & q1
            dx.append(np.diff(x, axis=ax)[use])
            dr.append(np.diff(ref, axis=ax)[use])
        xx, rr = np.concatenate(dx), np.concatenate(dr)
        rows[label] = dict(edges=len(xx), l2_relative=relative(xx, rr) if len(xx) else None,
                           residual_rms=norm(xx - rr) / np.sqrt(rr.size) if len(xx) else None)
    return rows


def archive(cfg, g):
    ref = UNITS / f"ref_{cfg}.npz"
    z = npz(ref)
    r, rfull = z["gi_px"].astype(float), z["total_px"].astype(float)
    floor = np.zeros(RES * RES, bool)
    floor[g["center_pix"]] = True
    floor = floor.reshape(RES, RES)
    scores = ndimage.uniform_filter(r[:5].mean((0, 3)), 3)
    cy, cx = np.unravel_index(np.argmax(np.where(floor, scores, -np.inf)), floor.shape)
    yy, xx = np.indices(floor.shape)
    roi = floor & (abs(yy - cy) <= 12) & (abs(xx - cx) <= 12)
    plain = floor & ((yy - cy)**2 + (xx - cx)**2 >= 30**2)
    ims = dict(ref=r.mean(0), ref_full=rfull.mean(0), roi=roi, floor=floor)
    report = {}
    sources = ARMS if cfg == "SPH" else {"D3a": ("geo" if cfg == "SPH_moved" else "rgb")}
    files = {ref.name: sha(ref)}
    for arm, a in sources.items():
        path = UNITS / (f"frm_SPH_{a}.npz" if cfg == "SPH" else f"edit_E_D01_{a}_rebuilt.npz")
        f = npz(path)
        x = f["gi"].astype(float)
        files[path.name] = sha(path)
        ref1 = r[5:].mean(0)
        hist = hist_error(x, r, np.ones_like(roi))
        jk = np.array([hist_error(np.delete(x, i, 0), np.delete(r, i, 0), np.ones_like(roi))[0]
                       for i in range(len(r))])
        report[arm] = dict(whole=hist, whole_jackknife_se=float(np.sqrt(.9 * ((jk - jk.mean())**2).sum())),
                           roi=field_metrics(x.mean(0), ref1, roi),
                           roi_noise_corrected=hist_error(x, r[5:], roi),
                           ordinary=field_metrics(x.mean(0), ref1, plain))
        ims[arm] = x.mean(0)
        ims[arm + "_full"] = f["complete"].mean(0)
    return dict(roi_center=[int(cy), int(cx)], roi_pixels=int(roi.sum()), ordinary_pixels=int(plain.sum()),
                ref_split_rel_l2=relative(r[:5].mean(0)[roi], r[5:].mean(0)[roi]), arms=report, hashes=files), ims


def patch_projection(g, target, moments):
    """Exact spatial Gram inverse for incident moments, cell-average output LS/NNLS."""
    N = len(g["area"])
    inc = np.zeros_like(moments)
    out = np.zeros((N, S, 3))
    positive = np.zeros_like(out)
    t = np.array([[2, 1, 0], [1, 4, 1], [0, 1, 2]]) / 12
    gram = np.kron(t, t)
    mass = g["mass"]
    assert np.max(np.abs(gram.sum(1) - np.array([1, 2, 1, 2, 4, 2, 1, 2, 1]) / 16)) < 1e-12
    groups = {int(pid): np.flatnonzero(g["pid"] == pid) for pid in np.unique(g["pid"])}
    for pid, ids in groups.items():
        h = g["hats"][ids]
        assert abs(len(ids) * CELL**2 - g["area"][pid]) < 1e-10
        assert np.max(np.abs(h.mean(0) - mass[pid])) < 1e-12
        inc[pid] = np.linalg.solve(gram, (mass[pid, :, None, None] * moments[pid]).reshape(S, -1)).reshape(S, NB, 3)
        out[pid] = np.linalg.lstsq(h, target.reshape(-1, 3)[ids], rcond=None)[0]
        for ch in range(3):
            positive[pid, :, ch] = nnls(h, target.reshape(-1, 3)[ids, ch])[0]
    return inc, out, positive, groups


def scalar_field(g, coeff, prefix=""):
    return np.einsum("ms,msc->mc", g[prefix + "hats"], coeff[g[prefix + "pid"]])


def core_read(g, f, y):
    device = lambda x: torch.as_tensor(x, dtype=torch.float32, device=DEV)
    h = device(g["cam_hats"])
    pid, bn = [torch.as_tensor(g[f"cam_{k}"], device=DEV) for k in ("pid", "bn")]
    gang = C.Basis().angular(device(g["cam_tz"]), device(g["cam_tp"]))
    ff = {k: device(v) for k, v in f.items()}
    yy = device(y)[None]
    zeros = torch.zeros_like(yy[:, :, 0])
    chunks = []
    for i in range(0, len(pid), 8192):
        s = slice(i, i + 8192)
        cs, _ = C.evaluate(ff, yy, zeros, pid[s], bn[s], h[s], gang[s])
        chunks.append(to_np(cs[0]))
    return np.concatenate(chunks)


def learned_surface(g, f, y):
    """Project angular field to its cosine-weighted hemispherical mean, in radiance units."""
    mu = np.array([.25, .5, .25])
    z_hats = np.array([1 / 24, 1 / 4, 5 / 24])
    z0 = np.arange(NB) // 16 / 4
    ang = (z0[:, None, None] * mu[None, :, None] + z_hats[None, :, None] / 4) * mu[None, None, :]
    ang = ang.reshape(NB, 9)
    ang /= ang.sum()
    gain = np.einsum("ndcr,ndra,da->ncr", f["a"], f["phi"], ang)
    coef = np.einsum("ncr,nscr->nsc", gain, y)
    return scalar_field(g, coef).reshape(H, W, 3)


def fit_span(f, coeff, groups):
    """Positive latent weights fitting the angularly constant target on fixed a,phi."""
    rank = f["a"].shape[-1]
    y = np.zeros((*coeff.shape, rank))
    errors = []
    weights = np.sqrt(np.tile(np.outer([.25, .5, .25], [.25, .5, .25]).ravel(), NB))
    for pid in groups:
        if not np.any(coeff[pid]):
            continue
        for ch in range(3):
            matrix = np.einsum("dr,dra->dar", f["a"][pid, :, ch], f["phi"][pid]).reshape(-1, rank)
            unit = nnls(matrix * weights[:, None], weights, maxiter=rank * 30)[0]
            y[pid, :, ch] = coeff[pid, :, ch, None] * unit[None]
            errors.append(relative(matrix @ unit * weights, weights))
    return y, errors


def aggregate_camera(g, signal):
    rgb = signal * g["cam_thr"] / int(g["cam_spp"])
    flat = np.zeros((RES * RES, 3))
    np.add.at(flat, g["cam_pix"], rgb)
    return flat.reshape(RES, RES, 3)


def direction_metrics(g, inc, actual, splits):
    ang = [z["angular"].astype(float) / (4 * CELL)**2 for z in splits]
    ref = (ang[0] + ang[1]) / 2
    coarse_ref = ref.sum(3)
    def eval_coarse(coef):
        value = np.einsum("ms,msbc->mbc", g["hats"], coef[g["pid"]])
        return value.reshape(H // 4, 4, W // 4, 4, NB, 3).mean((1, 3))
    lump, project = eval_coarse(actual), eval_coarse(inc)
    iz = np.arange(NB) // 16
    z0 = iz / 4
    frac_z_lower = (z0 * .125 + .125**2 / 2) / (z0 * .25 + .25**2 / 2)
    weights = np.stack([frac_z_lower, frac_z_lower, 1 - frac_z_lower, 1 - frac_z_lower], 1) / 2
    neutral = coarse_ref[..., None, :] * weights[None, None, :, :, None]
    return dict(native_bin_rel_l2=relative(lump, coarse_ref), projected_bin_rel_l2=relative(project, coarse_ref),
                native_bin_noise=norm(ang[0].sum(3) - ang[1].sum(3)) / 2 / norm(coarse_ref),
                loss_subbin_neutral_rel_l2=relative(neutral, ref), subbin_noise=norm(ang[0] - ang[1]) / 2 / norm(ref),
                signed_proj_negative_fraction=float(np.maximum(-project, 0).sum() / coarse_ref.sum()),
                incident_bin_flux=coarse_ref.sum((0, 1, 3)).tolist()), coarse_ref


def analyze(cfg):
    g = npz(OUT / f"{cfg}_geometry.npz")
    cap = json.loads((OUT / f"{cfg}_capture.json").read_text())
    fit, a, b = [npz(OUT / f"{cfg}_{x}.npz") for x in P["splits"]]
    hist, images = archive(cfg, g) if cfg in P["configurations"] else (None, {})
    flux_to_e = lambda z: z["flux"].sum(0) / CELL**2
    floor_rho = g["rho"] / np.pi
    ea, eb = flux_to_e(a), flux_to_e(b)
    irradiance = (ea + eb) / 2
    rad = irradiance * floor_rho
    row = flux_to_e(fit).mean(-1)
    roi = ndimage.binary_dilation(row >= .1 * row.max(), iterations=6)
    boundary = (np.minimum(g["uv"], 1 - g["uv"]) < (2 * CELL / np.sqrt(g["area"][g["pid"]]))[:, None]).any(1)
    boundary = boundary.reshape(H, W)
    native = (a["deposit"].sum(0) + b["deposit"].sum(0)) / 2
    proj, ls, pos, groups = patch_projection(g, flux_to_e(fit) * floor_rho, fit["deposit"].sum(0))
    lump = scalar_field(g, native.sum(2)).reshape(H, W, 3)
    oracle_e = scalar_field(g, proj.sum(2)).reshape(H, W, 3)
    floor = dict(physical=rad, native_lambert=lump * floor_rho, gram_lambert=oracle_e * floor_rho,
                 output_ls=scalar_field(g, ls).reshape(H, W, 3), output_nnls=scalar_field(g, pos).reshape(H, W, 3))
    same_hats = core_read(g, {"a": np.ones((len(g["area"]), NB, 3, 1))}, pos[..., None])
    readout = relative(same_hats, scalar_field(g, pos, "cam_"))
    assert readout < P["gates"]["readout_rel_max"]
    pix_ref = aggregate_camera(g, rad.reshape(-1, 3)[g["cam_cell"]])
    ims = dict(physical=pix_ref, output_nnls=aggregate_camera(g, same_hats))
    cams = {"native_lambert": native.sum(2) * floor_rho, "gram_lambert": proj.sum(2) * floor_rho, "output_ls": ls}
    ims.update({key: aggregate_camera(g, scalar_field(g, coeff, "cam_")) for key, coeff in cams.items()})
    learned = {}
    for seed in P["checkpoints"]:
        f = npz(OUT / f"{cfg}_f{seed}.npz")
        y = (a[f"y{seed}"] + b[f"y{seed}"]) / 2
        real = (a[f"camera{seed}"] + b[f"camera{seed}"]) / 2
        ys, errors = fit_span(f, pos, groups)
        label, span = f"learned_{seed}", f"span_{seed}"
        ims[label] = aggregate_camera(g, real)
        ims[span] = aggregate_camera(g, core_read(g, f, ys))
        floor[label] = learned_surface(g, f, y)
        floor[span] = learned_surface(g, f, ys)
        replay = relative(core_read(g, f, y), real)
        assert replay < P["gates"]["readout_rel_max"]
        learned[seed] = dict(readout_replay_rel_l2=replay, span_angular_unit_median=float(np.median(errors)),
                             span_angular_unit_max=max(errors), latent_peak=float(y.max()))
    direction, _ = direction_metrics(g, proj, native, [a, b])
    split_noise = norm((ea - eb)[roi]) / 2 / norm(irradiance[roi])
    metrics = {}
    for k, x in floor.items():
        metrics[k] = dict(roi=field_metrics(x, rad, roi),
                          independent=[relative(x[roi], (er * floor_rho)[roi]) for er in (ea, eb)],
                          boundary=relative(x[roi & boundary], rad[roi & boundary]) if (roi & boundary).any() else None,
                          interior=relative(x[roi & ~boundary], rad[roi & ~boundary]),
                          jumps=jumps(x, rad, g["pid"].reshape(H, W), roi))
    cam_roi = np.zeros(RES * RES, bool)
    cam_roi[g["cam_pix"][roi.ravel()[g["cam_cell"]]]] = True
    cam_roi = cam_roi.reshape(RES, RES)
    cam = {k: field_metrics(v, pix_ref, cam_roi) for k, v in ims.items()}
    ctr = np.full(RES * RES, -1)
    ctr[g["center_pix"]] = g["center_pid"]
    DELIVER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{cfg}_fields.npz", **{f"floor_{k}": v for k, v in floor.items()},
                        **{f"camera_{k}": v for k, v in ims.items()},
                        **{f"archive_{k}": v for k, v in images.items()},
                        surface_roi=roi, camera_roi=cam_roi, pid=g["pid"].reshape(H, W), center_pid=ctr.reshape(RES, RES),
                        incident=irradiance, incident_lumped=lump, incident_gram=oracle_e)
    summary = dict(capture=cap, archive=hist, surface=dict(cells=int(roi.sum()), boundary_cells=int((roi & boundary).sum()),
                   patches=int(len(np.unique(g["pid"][roi.ravel()]))), split_mean_noise_rel_l2=split_noise,
                   split_difference_rel_l2=relative(ea[roi], eb[roi]), fields=metrics),
                   camera=dict(roi_pixels=int(cam_roi.sum()), fields=cam), directional=direction,
                   oracle=dict(native_eval_rel_l2=readout, learned=learned),
                   artifacts={p.name: sha(p) for p in OUT.glob(f"{cfg}_*.npz")})
    (DELIVER / f"{cfg}.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(cfg, "archive center", hist["roi_center"] if hist else None, "floor noise", round(split_noise, 5), flush=True)
    for k, row in metrics.items():
        print(k, "floor", round(row["roi"]["rel_l2"], 4), "camera", round(cam[k]["rel_l2"], 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=CONFIGS)
    analyze(parser.parse_args().config)
