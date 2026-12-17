"""WL137 Amendment 1 same-hit capacity and memory comparisons."""

import ctypes as ct
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import nnls
import torch

from compose import D01
from ports import DEVICE, DT, K, L, NB, O, FrozenResponse, LambertMomentControl, sender, tensor
from run137 import OUT, file_sha
from ports126 import stencil

PROTOCOL = Path(__file__).with_name("amendment1.json")
CELL = O.S8.HB_R
WIDTH, HEIGHT = O.S8.FACE_NB[0]


def memory():
    # GetProcessMemoryInfo reports per-process CPU memory, independent of CUDA allocator statistics.
    from ctypes import wintypes
    class Counters(ct.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (k, ct.c_size_t) for k in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                     "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                     "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
    values = Counters()
    values.cb = ct.sizeof(values)
    win = ct.windll.kernel32
    win.GetCurrentProcess.restype = wintypes.HANDLE
    info = ct.windll.psapi.GetProcessMemoryInfo
    info.argtypes = (wintypes.HANDLE, ct.POINTER(Counters), wintypes.DWORD)
    ok = info(win.GetCurrentProcess(), ct.byref(values), values.cb)
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                process_peak_working_set=values.PeakWorkingSetSize if ok else None,
                process_private_usage=values.PrivateUsage if ok else None)


def norm(x):
    return float(np.linalg.norm(x.ravel()))


def relative(a, b):
    return norm(a - b) / max(norm(b), 1e-100)


def metrics(a, b, roi):
    ta, tb = a[roi].mean(-1), b[roi].mean(-1)
    pa, pb = np.maximum(ta, 0), np.maximum(tb, 0)
    pa, pb = pa / pa.sum(), pb / pb.sum()
    coord = np.column_stack(np.nonzero(roi))
    centroid = pa @ coord
    return dict(rel_l2=relative(a[roi], b[roi]), flux_ratio=float(ta.sum() / tb.sum()),
                peak_ratio=float(ta.max() / tb.max()), overlap=float(np.minimum(pa, pb).sum()),
                centroid_cells=centroid.tolist(), centroid_delta_mm=1000 * CELL * norm(centroid - pb @ coord),
                extent_cells=np.sqrt(pa @ (coord - centroid)**2).tolist())


def hats(q, n):
    k = np.linspace(0., 1., n)
    return np.prod(np.maximum(1 - abs(q[:, :, None, None] - np.array(np.meshgrid(k, k, indexing="ij"))[None]) * (n - 1), 0), axis=1).reshape(-1, n*n)


def fit_output(target, uv, pid, n, positive):
    coeff = np.zeros((pid.max() + 1, n*n, 3))
    for p in np.unique(pid):
        m = pid == p
        A = hats(uv[m], n)
        b = target[m]
        coeff[p] = np.stack([nnls(A, ch)[0] for ch in b.T], 1) if positive else np.linalg.lstsq(A, b, rcond=None)[0]
    return coeff


def incoming(e, pid, uv):
    """Use the 7x7 incoming spatial moments, after the physical angular integral for Lambert."""
    source = e.reshape(-1, NB, 49, 9, 3).sum((1, 3))
    n = 7
    diag = np.full(n, 2 / (3 * (n - 1)))
    diag[[0, -1]] /= 2
    g = np.diag(diag) + np.diag(np.full(n-1, 1 / (6 * (n-1))), 1)
    G = np.kron(g + np.triu(g, 1).T, g + np.triu(g, 1).T)
    coeff = source / G.sum(1)[None, :, None]
    gram = np.linalg.solve(G, source)
    H = hats(uv, n)
    return [np.einsum("ms,msc->mc", H, v[pid]) for v in (coeff, gram)]


def direction_witness(carrier, patch):
    room = carrier.room
    pid = tensor([patch], torch.long)
    p = tensor(room.chart.cen[patch:patch+1])
    z = tensor([.56, .68])
    phi = tensor([.16, .29])   # both contained in the same native azimuth sector
    w = z[:, None] * room.PN[pid] + torch.sqrt(1 - z*z)[:, None] * (
        phi.cos()[:, None] * room.PT[pid] + phi.sin()[:, None] * room.PB[pid])
    rows = []
    for index in (0, 1):
        e = carrier.zeros()
        carrier.deposit(e, pid, p, w[index:index+1], torch.ones((1, 3), dtype=DT, device=DEVICE))
        rows.append(e.view(carrier.n, NB, K, 3)[patch].cpu().numpy().reshape(NB, 49, 9, 3))
    a, b = rows
    bins = [int(np.argmax(v.sum((1, 2, 3)))) for v in rows]
    assert bins[0] == bins[1]
    np.testing.assert_allclose(a.sum((1, 2)), b.sum((1, 2)), atol=1e-14)
    bn, point = carrier.coordinates(pid.expand(2), p.expand(2, -1), w)
    q = torch.stack((point[:, 2] * 4 - bn // 16, point[:, 3] * 16 - bn % 16), 1).cpu().numpy()
    nodes = np.stack(np.meshgrid(*([np.linspace(0, 1, 3)] * 2), indexing="ij"), -1).reshape(-1, 2)
    action = lambda x: np.exp(-np.square(x - [.25, .25]).sum(-1) / (2 * .32**2))
    return dict(bin=bins[0], incident_moment_l2=norm(a - b), physical_response=action(q).tolist(),
                functional_response=[float(v.sum((0, 1, 3)) @ action(nodes) / v.sum()) for v in rows])


class Queries:
    """Common chart endpoints for reference bridge, separable Lambert oracles and actual learned output."""
    def __init__(self, carrier, coeffs, bridge):
        self.c, self.coeffs = carrier, {k: tensor(v) for k, v in coeffs.items()}
        self.bridge = tensor(bridge.reshape(-1, 3))

    def __call__(self, name, pid, p):
        if name == "physical":
            fc = torch.zeros_like(pid)
            u, v = O.G.face_uv(p, fc)
            return self.bridge[O.S8.bin_index(fc, u, v)]
        coeff = self.coeffs[name]
        u, v = self.c.room.chart.uv(pid, p)
        n = int(np.sqrt(coeff.shape[1]))
        # The same tensor-product hat evaluator, specialized to the oracle's isotropic angular part.
        idx, weight = stencil(torch.stack((u, v), 1), (n, n))
        return (coeff[pid[:, None], idx] * weight[..., None]).sum(1)


def next_port(scene, bank, query, name, control):
    recv, x, w, send, y, weight = bank
    c = scene.carrier
    mask = c.room.rect[send] == 0
    e = c.zeros()
    c.deposit(e, recv[mask], x[mask], w[mask], query(name, send[mask], y[mask]) * weight[mask, None])
    return control.irradiance(e).cpu().numpy(), int(mask.sum())


def main():
    s = D01("SPH", res=128)
    c = s.carrier
    proto = json.loads(PROTOCOL.read_text())
    parts = []
    stages = {}
    for name, seed in proto["raw_splits"].items():
        torch.cuda.reset_peak_memory_stats()
        moment, maps, ledger = s.optical_flight(proto["atoms_per_split"], seed)
        parts.append((moment.cpu().numpy(), maps[:, :WIDTH*HEIGHT].sum(0).cpu().numpy() / CELL**2, ledger))
        stages[f"capture_{name}"] = memory()
        del moment, maps
        print("captured", name, flush=True)
    flux, a, b = [x[1] for x in parts]
    mean = (a + b) / 2
    rho = c.room.rho[0].cpu().numpy() / np.pi
    target = mean * rho
    roi = binary_dilation(flux.reshape(HEIGHT, WIDTH, 3).mean(-1) >= .1 * flux.mean(-1).max(), iterations=6)
    floor = roi.ravel()
    yy, xx = np.indices((HEIGHT, WIDTH))
    p = O.G.uv_to_world(0, tensor((xx.ravel() + .5) * CELL), tensor((yy.ravel() + .5) * CELL))
    pid = c.room.locate(torch.zeros(len(p), device=DEVICE, dtype=torch.long), p)
    uv = torch.stack(c.room.chart.uv(pid, p), 1).cpu().numpy()
    ids = pid.cpu().numpy()
    fit = flux * rho
    noise = norm((a-b)[floor]) / (2 * norm(mean[floor]))
    coeff = {k: fit_output(fit, uv, ids, 3, pos) for k, pos in (("signed3", False), ("positive3", True))}
    query = Queries(c, coeff, target)
    initial = query("positive3", pid, p).cpu().numpy()
    if relative(initial[floor], target[floor]) > max(.05, 2 * noise):
        coeff["positive5"] = fit_output(fit, uv, ids, 5, True)
        coeff["signed5"] = fit_output(fit, uv, ids, 5, False)
    query = Queries(c, coeff, target)
    fallback = (parts[1][0] + parts[2][0]) / 2
    lump, gram = incoming(fallback, ids, uv)
    control = LambertMomentControl(c)
    lambert = control(tensor(fallback))
    ck = OUT / "opaque.pt"
    model = sender()
    model.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=True))
    torch.cuda.reset_peak_memory_stats()
    learned = FrozenResponse(c, model)(tensor(fallback))
    normals = c.room.PN[pid]
    # Angular evaluation at the true floor normal for the D01 Lambert target.
    fields = {name: query(name, pid, p).cpu().numpy() for name in ("physical", *coeff)}
    fields.update(incoming_lumped=lump*rho, incoming_gram=gram*rho,
                  encoded_lambert=c.sample(lambert, pid, p, normals).cpu().numpy(),
                  learned=c.sample(learned, pid, p, normals).cpu().numpy())
    stages["response_fields"] = memory()
    boundary = (np.minimum(uv, 1-uv) <= 2 * CELL / .25).any(1)
    stat = {}
    for k, x in fields.items():
        row = metrics(x.reshape(HEIGHT, WIDTH, 3), target.reshape(HEIGHT, WIDTH, 3), roi)
        row["boundary"] = relative(x[floor & boundary], target[floor & boundary])
        row["interior"] = relative(x[floor & ~boundary], target[floor & ~boundary])
        stat[k] = row
    records, _ = s.camera(16, 1371119)
    imag, cam = {}, {}
    pix, cp, xp, direction, w = records["room"]
    use = c.room.rect[cp] == 0
    pix, cp, xp, direction, w = [z[use] for z in (pix, cp, xp, direction, w)]
    camera_mask = torch.zeros(s.res**2, dtype=torch.bool, device=DEVICE)
    u, v = O.G.face_uv(xp, torch.zeros_like(cp))
    camera_mask[pix[tensor(floor, torch.bool)[O.S8.bin_index(torch.zeros_like(cp), u, v)]]] = True
    for name in ("physical", *coeff, "learned"):
        f = c.sample(learned, cp, xp, direction) if name == "learned" else query(name, cp, xp)
        rendered = torch.zeros((s.res**2, 3), dtype=DT, device=DEVICE)
        rendered.index_add_(0, pix, f*w/16)
        imag[name] = rendered.cpu().numpy()
        m = camera_mask.cpu().numpy()
        cam[name] = relative(imag[name][m], imag["physical"][m])
    del learned, lambert, fallback
    shape = {}
    ref = []
    for kappa, seed in ((8, 1371121), (64, 1371123), (64, 1371129)):
        torch.cuda.reset_peak_memory_stats()
        bank = s.relation(kappa, seed)
        out, n = next_port(s, bank, query, "physical", control)
        ref.append(out)
        row = {name: relative(next_port(s, bank, query, name, control)[0], out) for name in coeff}
        shape[str(seed)] = dict(kappa=kappa, floor_sender_hits=n,
                                bank_bytes=sum(z.nbytes for z in bank), relative_next_irradiance=row)
        stages[f"next_{kappa}_{seed}"] = memory()
        del bank
    stages["logical"] = dict(incident_fp64=c.n*NB*K*3*8, outgoing3_fp32=c.n*NB*K*3*4,
                             outgoing5_fp32=c.n*NB*25*49*3*4,
                             operator_parameters=sum(x.nbytes for x in model.parameters()),
                             operator_geometry_and_angles=sum(x.nbytes for x in model.buffers()))
    report = dict(protocol_sha256=file_sha(PROTOCOL), revision=s.be.revision(), checkpoint_sha256=file_sha(ck),
                  gpu=torch.cuda.get_device_name(), dtype=dict(opaque_moments="float64", response="float32"),
                  reference_noise=noise, surface=stat, isolated_camera=cam, next_receiver=shape,
                  dense_reference_mean_noise=norm(ref[1]-ref[2]) / norm(ref[1]+ref[2]),
                  dense_native_l2=relative(ref[0], (ref[1]+ref[2])/2),
                  direction=direction_witness(c, int(np.unique(ids)[65])), memory=stages,
                  optical_ledgers=[x[2] for x in parts],
                  source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                        creationflags=subprocess.CREATE_NO_WINDOW).decode().strip())
    (OUT / "capacity.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez_compressed(OUT / "capacity_fields.npz", roi=roi, pid=ids.reshape(HEIGHT, WIDTH),
                        **{k: v.reshape(HEIGHT, WIDTH, 3) for k, v in fields.items()},
                        **{f"camera_{k}": v.reshape(s.res, s.res, 3) for k, v in imag.items()})
    print(json.dumps({k: report[k] for k in ("reference_noise", "surface", "isolated_camera", "next_receiver")}), flush=True)


if __name__ == "__main__":
    main()
