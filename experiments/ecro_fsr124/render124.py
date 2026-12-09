
"""Actual paired WL115 LOW + WL124 HIGH render; coefficient-domain GPU lookup."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from backend124 import C, T, NB, CA, RP, G, D115, F, U, dr, mi, deflate
from model124 import ARMS, Refinement, parts
from train124 import load_base

import stageB115 as SB

# Full registered cameras for four FRESH fixtures; W0 sequence at every state.
# Two WL114 HELD_SEEN cameras via the same archived registry.
SELECT = ("N5_", "N6_", "N7_", "N8_", "F4_", "SEQ_E_fresh_")
OWN_CASE = "N5_W0"


def views():
    return {tag: v for tag, v in SB.eval_views().items()
            if tag.startswith(SELECT) and (not tag.startswith("SEQ_E_fresh_") or tag.endswith("_W0"))}


class Context(T.Ctx115):
    def lookup(self, rep, cap):
        kind = rep["kind"]
        if kind != "compact":
            return super().lookup(rep, cap)
        k = rep["knots"]
        pid, bn = cap["pid"], cap["bin"]
        x, y = (4 * dr.clamp(cap[key], 0, 1) for key in ("a", "b"))
        ix, iy = (U(dr.minimum(dr.floor(q), 3)) for q in (x, y))
        parent = 16 * pid + ix + 4 * iy
        base = (parent * NB + bn) * 3
        addr = dr.gather(U, rep["address"], parent)
        w = dr.gather(F, rep["weight"], parent)
        active = cap["act"] & (w > 0)
        preblended = rep.get("preblended", False)
        if rep["functional"]:
            px, py = (k - 1) * (x - F(ix)), (k - 1) * (y - F(iy))
            u, v = (U(dr.minimum(dr.floor(q), k - 2)) for q in (px, py))
            a, b = px - F(u), py - F(v)
            tap = (addr * k * k + u + k * v) * NB + bn
            offsets = (0, NB, k * NB, (k + 1) * NB)
        else:
            u, v = (U(dr.minimum(dr.floor(4 * q), 3)) for q in (x - F(ix), y - F(iy)))
            tap = (addr * 16 + u + 4 * v) * NB + bn
            offsets = (0,)
        out = []
        for c in range(3):
            fallback = (cap["act"] & ~active) if preblended else cap["act"]
            old = dr.gather(F, rep["T"], base + c, fallback)
            q = [dr.gather(F, rep["coeff"], 3 * (tap + i) + c, active) for i in offsets]
            if rep["functional"]:
                lo = dr.fma(a, q[1] - q[0], q[0])
                hi = dr.fma(a, q[3] - q[2], q[2])
                val = dr.maximum(dr.fma(b, hi - lo, lo), 0.)
            else:
                val = q[0]
            out.append(dr.select(active, val if preblended else (1 - w) * old + w * val, old))
        return out


def measured(report, key, fn):
    RP.sync()
    t0 = time.perf_counter()
    value = fn()
    RP.sync()
    report[key] = time.perf_counter() - t0
    return value


class State:
    """One source-independent geometry. C and P/Q still belong to Gen117."""
    def __init__(self, v, model):
        self.timing = {}
        self.model = model
        light = T.PT.Lights(v["l"])
        shared = RP.Rep(v["g"], model, "car", light)
        # Same object and data as the original context. Dispatch only the
        # lookup override to avoid reconstructing transport or the OptiX scene.
        shared.ctx.__class__ = Context
        self.rep, self.ctx, self.gs = shared, shared.ctx, shared.gs
        self.light, self.source = light, shared.src
        self.timing.update({k: val / 1000 for k, val in shared.T.items()})
        self.gen = G.Gen117(model, "dense")
        self.cache = measured(self.timing, "shared_layout", lambda: self.gen.prepare(self.gs))
        self.token = measured(self.timing, "shared_token", lambda: self.gen.tokens(self.gs, self.cache))
        self.f = measured(self.timing, "shared_factor", lambda: self.gen.factors(self.gs, self.cache))
        ex = shared.extra
        address = np.zeros_like(ex["w"], dtype=np.uint32)
        address[ex["ap"], ex["asub"]] = np.arange(len(ex["ap"]), dtype=np.uint32)
        self.address = U(address.ravel())
        self.weight = F(ex["w"].ravel())
        self.ap, self.a_sub = self.gs.act_pid, self.gs.act_sub
        self.be = torch.cat((model.bin_dirs, model.bin_emb), -1)
        self.pdesc = self.gs.desc[self.ap, self.a_sub]
        self.se = model.sub_emb[self.a_sub]
        self.active_token = self.token[self.ap]
        self.blend = torch.as_tensor(ex["w"][ex["ap"],ex["asub"]],device="cuda")[:,None,None,None]
        self.uniform = {"kind": "pc", "Kp": U(np.full(self.ctx.N, 4, np.uint32)),
                        "off": U(np.arange(self.ctx.N, dtype=np.uint32) * 16 * NB)}
        self.coarse = {"kind": "pc", "Kp": U(np.ones(self.ctx.N, np.uint32)),
                       "off": U(np.arange(self.ctx.N, dtype=np.uint32) * NB)}
        dr.eval(self.address, self.weight, self.uniform["off"], self.uniform["Kp"],
                self.coarse["off"], self.coarse["Kp"])

    def activate(self, report, cfg=None):
        if cfg is not None:
            self.light = T.PT.Lights(cfg)
            self.source = measured(report, "source_encode", lambda: torch.as_tensor(
                self.ctx.source(self.light), device="cuda").unsqueeze(0))
        own = measured(report, "activation", lambda: tuple(x[0] for x in parts(self.f, self.gs, self.source)))
        return {"single": own[0], "global": own[1], "combined": own[0] + own[1]}

    def baseline(self, y, report, include_coarse=True):
        b_ = measured(report, "dense_contract", lambda: (self.f["a_sub"] * y[:,None,None]).sum(-1))
        dense = self.on_gpu(b_, self.uniform)
        if not include_coarse:
            return dense, None
        b = measured(report, "coarse_contract", lambda: (self.f["a"] * y[:,None]).sum(-1))
        return dense, self.on_gpu(b, self.coarse)

    @staticmethod
    def on_gpu(table, layout, key="T"):
        # Mitsuba imports the CUDA tensor directly. The owner remains referenced
        # through the readout and no NumPy / host staging is used.
        table = table.contiguous()
        value = F(table.reshape(-1))
        dr.eval(value)
        return {**layout, key: value, key + "_owner": table}

    def compact(self, head, y, dense, report, blend=True):
        nodes = measured(report, "basis_geometry", lambda: head.node_desc(self.gs.cdesc))
        rgb = measured(report, "generate_materialize_contract", lambda: head.contract(
            self.active_token, self.be, self.se, self.pdesc, nodes, y[self.ap]))
        if blend:
            measured(report, "blend_precompute", lambda: self.preblend(rgb, dense))
        layout = {**dense, "kind": "compact", "address": self.address, "weight": self.weight,
                  "knots": head.knots, "functional": head.functional, "preblended": blend}
        return measured(report, "gpu_interop", lambda: self.on_gpu(rgb, layout, "coeff"))

    def preblend(self, rgb, dense):
        # The basis weights sum to one. The original per-subcell blend
        # therefore commutes with both the PC and the functional lookup.
        base = dense["T_owner"][self.ap,self.a_sub][:,None]
        rgb.mul_(self.blend).add_(base * (1-self.blend))

    def historical(self, y, dense, report):
        def native():
            gen = G.Gen117(self.model, "car", chunk_rows=32768)
            f = gen.heads_child(self.token, self.gs)
            return (f * y[self.ap,None,None]).sum(-1)
        rgb = measured(report, "legacy_child_contract", native)
        measured(report, "legacy_blend_precompute", lambda: self.preblend(rgb, dense))
        layout = {**dense, "kind": "compact", "address": self.address, "weight": self.weight,
                  "knots": 4, "functional": False, "preblended": True}
        return self.on_gpu(rgb, layout, "coeff")

    def state_bytes(self, dense, rep, head):
        n_active = len(self.ap)
        nb = rep["coeff_owner"].nbytes
        dense_bytes = dense["T_owner"].nbytes
        common_parts = dict(relation_rays=self.gs.hit.nbytes + self.gs.dbin.nbytes,
                            source=self.source.nbytes, patch_geom=sum(
                                np.asarray(getattr(self.ctx.G, k)).nbytes
                                for k in ("PC", "PN", "PT", "PAREA", "PMAT")),
                            shared_factors=sum(x.nbytes for x in self.f.values()),
                            relation_layout=sum(x.nbytes for x in self.cache.values()),
                            parent_decoder_descriptors=self.gs.desc.nbytes,
                            shared_network=sum(x.nbytes for x in (*self.model.parameters(), *self.model.buffers())),
                            device_patch_metadata=sum(getattr(self.gs,k).nbytes for k in ("pc","pn","pt","area","mat")
                                                      if isinstance(getattr(self.gs,k,None),torch.Tensor)),
                            readout_patch_indices=self.ctx.N * 2 * np.dtype(np.uint32).itemsize,
                            dense_rgbs=dense_bytes,
                            blend_and_address=self.rep.extra["w"].size * 8,
                            active_blend_values=self.blend.nbytes,
                            original_child_descriptors=self.gs.cdesc.nbytes,
                            generator_inputs=sum(x.nbytes for x in (self.active_token, self.pdesc, self.se, self.be)),
                            learned_head_parameters=sum(p.nbytes for p in head.parameters()))
        return dict(active_subcells=n_active, basis_geometry_parameters=0,
                    coefficients=n_active * head.knots**2 * NB,
                    factor_equivalent_bytes=nb * self.model.R,
                    factor_peak_tile_payload_bytes=min(32768,n_active*head.knots**2*NB)*3*self.model.R*4,
                    contracted_bytes=nb, common_accounted=common_parts,
                    readout_representation_bytes=nb+dense_bytes+common_parts["blend_and_address"]+
                        common_parts["readout_patch_indices"],
                    transport_payload_lower_bound_bytes=nb+sum(common_parts.values()))


def load_heads(root, seed, model):
    heads = {}
    for arm in ARMS:
        obj = torch.load(root / "training" / str(seed) / f"{arm}.pt",
                         map_location="cuda", weights_only=True)
        assert obj["model_seed"] == seed and obj["arm"] == arm
        head = Refinement(model, arm, 0).cuda().eval()
        head.load_state_dict(obj["head"])
        heads[arm] = head
    return heads


def oracle_streams(tag, i):
    with np.load(D115 / "stageB" / "streams" / f"stream_{tag}_{i}.npz") as z:
        return {"pc4_oracle": z["hl|PC4_O"], "car_oracle": z["hl|CAR_O"]}


@torch.no_grad()
def render(root, seed, spp, res, only=None):
    out = root / "render" / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    model = load_base(seed)
    heads = load_heads(root, seed, model)
    for tag, v in views().items():
        if only is not None and tag not in only:
            continue
        todo = [i for i in range(2) if not (out / f"{tag}_{i}.npz").is_file()]
        if not todo:
            continue
        state = State(v, model)
        timings = state.timing
        y = state.activate(timings)
        dense, coarse = state.baseline(y["combined"], timings)
        reps = {a: state.compact(h, y["combined"], dense, timings.setdefault(a, {})) for a,h in heads.items()}
        reps["car_historical"] = state.historical(y["combined"], dense, timings)
        reps["coarse"], reps["dense4"] = coarse, dense
        if tag == OWN_CASE:
            for name in ("single", "global"):
                d, _ = state.baseline(y[name], {})
                for arm, head in heads.items():
                    reps[f"{arm}_{name}"] = state.compact(head, y[name], d, {})
        torch.cuda.empty_cache()
        for j in todo:
            t0 = time.perf_counter()
            img = state.ctx.readout_multi(state.light, dict(v["cam"], res=res), res, spp, v["seeds"][j],
                                          reps, b=min(64,spp), group=4)
            elapsed = time.perf_counter() - t0
            extra = oracle_streams(tag, j) if spp == 4096 and res == C.RES else {}
            packed = {"ro_e1": img.pop("e1").astype(np.float32),
                      "ro_e2": img.pop("e2").astype(np.float32),
                      **{f"hl|{k}": x.astype(np.float32) for k,x in {**img,**extra}.items()}}
            deflate(out / f"{tag}_{j}.npz", {**packed,
                    "meta": json.dumps(dict(tag=tag, seed=v["seeds"][j], spp=spp, res=res,
                                            seconds=elapsed,timing=timings))})
            print(f"render model {seed} {tag}/{j}: {elapsed:.2f}s",flush=True)
        del reps, dense, coarse, y, state
        gc.collect()
        torch.cuda.empty_cache()


def configure():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--spp", type=int, default=4096)
    parser.add_argument("--res", type=int, default=C.RES)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    configure()
    render(args.root, args.seed, args.spp, args.res, args.only)
