"""Historical-interface null witness and archived opaque-supervision coverage."""

import json
import numpy as np
import torch

from analyze import DELIVER, npz
from capture import BASE, C, DEV, OUT, ROOT, sha


def paired_directions(f, pid):
    """Replay the within-bin collision design from WL125B/WL126D on core132."""
    device = lambda x: torch.as_tensor(x, device=DEV, dtype=torch.float32)
    local = np.array([[0.25, 0.75], [0.75, 0.25]])
    spatial = C.Basis().spatial(device([0.37]), device([0.64]))
    within_old = C.Basis(7, 7, 3, 3)
    old_h = within_old.spatial(device([0.37]), device([0.64]))[0]
    old_g = within_old.angular(device(local[:, 0]), device(local[:, 1]))
    moments = old_h[None, :, None] * old_g[:, None, :]
    # Each field is one equal-flux impulse in the same cos-theta/phi bin.
    e = torch.zeros((2, 1, 9, 64, 3), device=DEV)
    e[:, 0, :, 17] = spatial[:, :, None]
    latent = C.node_activations({"c": device(f["c"][pid:pid + 1])}, e)
    dot_old = np.exp(-np.square(local - local[0]).sum(1) / (2 * .18**2))
    assert torch.equal(latent[0], latent[1])
    assert not torch.equal(moments[0], moments[1])
    return dict(bin=17, coordinates=local.tolist(), native_equal_bitwise=bool(torch.equal(e[0], e[1])),
                latent_equal_bitwise=bool(torch.equal(latent[0], latent[1])),
                historical_moment_l1=float((moments[0] - moments[1]).abs().sum()),
                directional_probe_response=dot_old.tolist())


def distribution(x, area, patch_ids, mass):
    """Flux concentration for nonnegative input moments, integrated over receiver charts."""
    local = np.maximum(x[..., patch_ids, :, :, :], 0)
    coefficient_flux = local * area[patch_ids, None, None, None] * mass[patch_ids, :, None, None]
    patch_flux = coefficient_flux.sum((-3, -2, -1))
    total = patch_flux.sum(-1)
    v = np.maximum(total, 1e-100)
    return np.stack((total, patch_flux.max(-1) / v,
                     coefficient_flux.sum((-4, -3, -1)).max(-1) / v,
                     1 / np.maximum(np.square(patch_flux / v[..., None]).sum(-1), 1e-100)), -1)


def audit():
    g = npz(OUT / "SPH_geometry.npz")
    patch_ids = np.unique(g["pid"])
    f = npz(OUT / "SPH_f13211.npz")
    data = BASE / "d01_data"
    matched = npz(OUT / "SPH_test_a.npz")["deposit"].sum(0)
    native = distribution(matched, g["area"], patch_ids, g["mass"])
    ar = []
    keys = None
    for path in sorted((data / "train").glob("g[0-9][0-9][0-9][0-9].npz")):
        with np.load(path) as z:
            keys = list(z.files)
        with np.load(path.with_name(f"{path.stem}_pt132.npz")) as z:
            ar.extend(distribution(z["sigma"], g["area"], patch_ids, g["mass"]).tolist())
    side = data / "train/g0000_pt132.npz"
    with np.load(side) as z:
        side_keys = list(z.files)
    sample = data / "train/g0000.npz"
    data_fields = ["floor_flux", "max_patch_fraction", "max_incident_bin_fraction", "patch_inverse_simpson"]
    # Approximate signal/noise from independent f2 halves, where retained.
    noise = []
    for i in range(16):
        with np.load(data / "train" / f"g{i:04}.npz") as z:
            if "f2b" not in z:
                break
            v = np.asarray(z["f2b"], dtype=float)
            split_ax = next(d for d in range(v.ndim - 3) if v.shape[d] == 2)
            a, b = np.moveaxis(v, split_ax, 0)
            a, b = a[..., patch_ids, :, :], b[..., patch_ids, :, :]
            noise.append(float(np.linalg.norm(a - b) / np.linalg.norm(a + b)))
    row = dict(paired_direction=paired_directions(f, int(patch_ids[0])), fields=data_fields,
               fix_floor=native.tolist(), archive_train_keys=keys, archive_sidecar_keys=side_keys,
               archived_train_sample_sha256=sha(sample), sidecar_sample_sha256=sha(side),
               training_light_fields=len(ar), training_quantiles=np.quantile(ar, [.05, .5, .95, 1], axis=0).tolist() if ar else None,
               f2_half_noise_norm_median=float(np.median(noise)) if noise else None, f2_half_noise_items=len(noise),
               protocol_sha256=sha(ROOT / "experiments/ecro_receiver136/protocol.json"))
    (DELIVER / "training_audit.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)


if __name__ == "__main__":
    audit()
