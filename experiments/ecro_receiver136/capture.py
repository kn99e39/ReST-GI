"""WL136 capture of the original FIX composition and its first floor receiver."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "ecro_int132"))
import eval132_d01 as E

O = E.O132
C = O.CORE
DEV = O.DEV
CELL = O.S8.HB_R
W, H = O.S8.FACE_NB[0]
PROTOCOL = HERE / "protocol.json"
P = json.loads(PROTOCOL.read_text())
POSE_PROTOCOL = HERE / "pose_supplement.json"
POSE = json.loads(POSE_PROTOCOL.read_text())
CONFIGS = P["configurations"] + list(POSE["poses_fraction_of_WL132_move"])
BASE = ROOT / "results/int132/primary"
OUT = ROOT / "results/receiver136/primary"


def to_np(x):
    return x.detach().cpu().numpy()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FloorCapture(O.CaptureSink):
    """Keep native accounting and independently collect floor directional histograms."""

    def __init__(self, *args):
        super().__init__(*args)
        self.angular = torch.zeros((H // 4 * (W // 4) * O.NB * 4, 3), device=DEV, dtype=O.DT)
        self.counts = torch.zeros((O.NFAM,), device=DEV, dtype=torch.int64)

    def put(self, fam, og, o, w, flux, tir=None, face=None):
        super().put(fam, og, o, w, flux, tir, face)
        ow = self.pl.rigid.to_world_p(o)
        ww = self.pl.rigid.to_world_d(w)
        fc, u, v, t = O.room_hit_lights(ow, ww, self.lights)
        use = (fc == 0) & (O.S8.bin_index(fc, u, v) >= 0)
        self.counts[fam] += use.sum()
        pos = ow[use] + t[use, None] * ww[use]
        pid = self.ri.locate(fc[use], pos)
        bn, tz, tp = self.ri.dir_bin(pid, -ww[use])
        cell = (v[use] / (4 * CELL)).long() * (W // 4) + (u[use] / (4 * CELL)).long()
        sector = 2 * (tz >= 0.5).long() + (tp >= 0.5).long()
        self.angular.index_add_(0, (cell * O.NB + bn) * 4 + sector, flux[use])


def floor_chart(ri):
    vu = torch.meshgrid(torch.arange(H, device=DEV, dtype=O.DT),
                        torch.arange(W, device=DEV, dtype=O.DT), indexing="ij")
    v, u = [(a.flatten() + 0.5) * CELL for a in vu]
    pos = O.G.uv_to_world(0, u, v)
    pid = ri.locate(torch.zeros_like(u, dtype=torch.long), pos)
    hats, cu, cv = ri.chart_hats(pid, pos)
    # Native cell boundaries align with every floor hat knot. The product hats
    # are bilinear within a cell, so its center is the exact cell average.
    for t in (cu, cv):
        knots = t * (ri.chart.basis.su - 1)
        assert float(torch.min(torch.abs(knots - knots.round()))) > 0.001
    assert float((hats.sum(1) - 1).abs().max()) < 1e-12
    a = ri.chart.mass[pid.cpu().numpy()]
    assert np.max(np.abs(a - np.array([1, 2, 1, 2, 4, 2, 1, 2, 1]) / 16)) < 1e-10
    return dict(pid=to_np(pid), hats=to_np(hats), uv=to_np(torch.stack((cu, cv), 1)),
                area=to_np(ri.area), mass=ri.chart.mass)


def camera(be, ri, n, seed, center=False):
    """Read actual camera primary positions with the WL132 sampler and admission."""
    res = be.res
    lanes = res * res * n
    sampler = O.TD.Rng(seed * 1000003, lanes)
    pix = O.dr.arange(O.U, lanes) // n
    dx, dy = (0.5, 0.5) if center else (sampler.next_1d(), sampler.next_1d())
    px = O.mi.Point2f(O.F(pix % res) + dx, O.F(pix // res) + dy) / res
    ray, _ = be.ctx.sensor.sample_ray(0.0, 0.5, px, O.mi.Point2f(0.5))
    recs = []
    O._walk(be.ctx, ray, sampler, 1, lambda k, rec: recs.append(rec))
    rec = recs[0]
    pix = np.arange(lanes) // n
    sel = rec["vert"] & (rec["pid"] >= 0)
    use = np.zeros(lanes, bool)
    rect = to_np(ri.rect)
    use[sel] = rect[rec["pid"][sel]] == 0
    pid = C.torch.as_tensor(rec["pid"][use], device=DEV)
    pos, outgoing = O._t(rec["p"][use]), -O._t(rec["d"][use])
    face = torch.zeros_like(pid)
    assert torch.equal(ri.locate(face, pos), pid)
    u, v = O.G.face_uv(pos, face)
    cell = (v / CELL).long() * W + (u / CELL).long()
    hats, _, _ = ri.chart_hats(pid, pos)
    bn, tz, tp = ri.dir_bin(pid, outgoing)
    return dict(pid=to_np(pid), pix=pix[use], cell=to_np(cell), hats=to_np(hats), bn=to_np(bn),
                tz=to_np(tz), tp=to_np(tp), thr=rec["thr"][use], spp=n)


def capture(cfg):
    OUT.mkdir(parents=True, exist_ok=True)
    supplemental = cfg in POSE["poses_fraction_of_WL132_move"]
    options = POSE if supplemental else P
    config = E.config_of("SPH" if supplemental else cfg)
    if supplemental:
        t0, t1 = [np.asarray(E.config_of(name)["t"]) for name in ("SPH", "SPH_moved")]
        config = dict(config, name=cfg, t=(t0 + POSE["poses_fraction_of_WL132_move"][cfg] * (t1 - t0)).tolist())
    be = O.D.D01Backend(config, res=128)
    learned, models = {}, {}
    revision = be.revision()
    K, opt = O.make_K(be.pl, O.ARMS["D3"].K)
    for seed in P["checkpoints"]:
        path = BASE / "train" / f"d01_h2_s{seed}" / "model.pt"
        model, basis, info = E.load_model(path, "h2", False, f"h2_s{seed}")
        archived = json.loads((BASE / "eval/d01/units" / f"frm_SPH_D3_h2_s{seed}.json").read_text())
        assert info["file_sha256"] == archived["model"]["file_sha256"] == sha(path)
        assert info["param_sha256_loaded"] == archived["model"]["param_sha256_loaded"]
        learned[seed] = O.H2State(be, model, basis)
        models[seed] = dict(file=info["file_sha256"], params=info["param_sha256_loaded"],
                            bound=learned[seed].ckpt, rank=int(learned[seed].f["c"].shape[-1]))
    h2 = learned[P["checkpoints"][0]]
    ri = O.RoomIndex(be, h2.chart)
    geometry = floor_chart(ri)
    camera_seed = E.batch_seeds(E.CFG_IDX.get(cfg, E.CFG_IDX["SPH"]), 0)["camera"]
    centers = camera(be, ri, 1, camera_seed, center=True)
    rays = camera(be, ri, 16, camera_seed)
    np.savez_compressed(OUT / f"{cfg}_geometry.npz", **geometry,
                        **{f"cam_{k}": v for k, v in rays.items()},
                        **{f"center_{k}": v for k, v in centers.items()}, rho=to_np(ri.rho[0]),
                        sigma=to_np(h2.sigma[0]))
    for seed, state in learned.items():
        np.savez_compressed(OUT / f"{cfg}_f{seed}.npz", **{k: to_np(state.f[k]) for k in ("a", "c", "phi")})
    rows = {}
    for label, seed in options["splits"].items():
        light, = be.cfg["lights"]
        atoms = lambda nb, g: O.S8.atoms(be.pl, light, nb, g)
        with patch.object(O, "CaptureSink", FloorCapture):
            src = O.compose_source("FIX", be.pl, [light], K, atoms, options["atoms_per_split"],
                                   P["atom_batch"], seed, ri)
        sink = src.sink
        closure = sink.closure()
        assert max(x["deposit_vs_hit_rel"] for x in closure.values()) < P["gates"]["closure_rel_max"]
        flux = sink.maps[:O.NFAM, :W * H].reshape(O.NFAM, H, W, 3)
        angular = sink.angular.reshape(H // 4, W // 4, O.NB, 4, 3)
        pooled = flux.sum(0).reshape(H // 4, 4, W // 4, 4, 3).sum((1, 3))
        err = (pooled - angular.sum((2, 3))).abs().max() / pooled.abs().max()
        assert float(err) < P["gates"]["closure_rel_max"]
        deposits = torch.stack([src.e_dep(k) for k in range(O.NFAM)])
        inputs = deposits.sum(0)
        arrays = {}
        for checkpoint, state in learned.items():
            y = state.respond(inputs)
            per_family = sum(state.respond(dep) for dep in deposits)
            linearity = (y - per_family).abs().max() / y.abs().max()
            arrays[f"y{checkpoint}"] = to_np(y[0])
            data = torch.as_tensor(rays["pid"], device=DEV)
            args = [torch.as_tensor(rays[k], device=DEV) for k in ("hats", "bn", "tz", "tp")]
            L, _ = state.eval_latent(y, data, *args)
            arrays[f"camera{checkpoint}"] = to_np(L)
            assert float(linearity) < 1e-6
            assert C.sha256_state_dict(state.model.state_dict()) == state.ckpt
        np.savez_compressed(OUT / f"{cfg}_{label}.npz", flux=to_np(flux), deposit=to_np(deposits),
                            angular=to_np(angular), **arrays)
        rows[label] = dict(seed=seed, families=closure, first_floor_counts=to_np(sink.counts).tolist(),
                           pooled_rel_error=float(err), n_put=sink.n_put, n_hit=sink.n_hit, optical=src.ledgers)
        print(cfg, label, rows[label]["first_floor_counts"], flush=True)
    manifest = dict(config=be.cfg, revision=revision, chart=h2.chart.digest(), relation=E.relation_digest(h2.rel),
                    protocol_sha256=sha(PROTOCOL), runner_sha256=sha(Path(__file__)),
                    supplement_sha256=sha(POSE_PROTOCOL) if supplemental else None,
                    atom_budget=options["atoms_per_split"], camera_seed=camera_seed,
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                creationflags=subprocess.CREATE_NO_WINDOW).decode().strip(),
                    source_manifest=O.code_manifest(), optical_checkpoint=opt.checkpoint,
                    checkpoints=models, runs=rows)
    (OUT / f"{cfg}_capture.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=CONFIGS)
    capture(parser.parse_args().config)
