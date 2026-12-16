"""Inference lifecycle for the historical E2P evaluator."""

import copy
import time
from types import SimpleNamespace

import numpy as np
import torch

import h2_133 as H

RD, L, W = H.RD, H.L, H.W


class LightCohort:
    """Current E2 geometry and the admitted light encoder inputs."""

    def sources(self, kind, cfg):
        if kind != "light":
            raise ValueError("E2 inference supports the historical E2 light encoder.")
        return W.light_atoms(self.ctx, cfg["lights"], self.source_patches)


def build_edit(base_state, proto, record=None):
    """Rebuild both admitted coupling backends from the original per-bank sample schedule."""
    def phase(name, fn):
        if record is None:
            return fn()
        H.sync()
        start = time.perf_counter()
        value = fn()
        H.sync()
        record[name] = (time.perf_counter() - start) * 1000
        return value

    base, original = base_state["co"], base_state["ch"]
    if base.tag != "E2_T0" or base.sss:
        raise ValueError("This lifecycle is bound to WL126D E2P.")
    co = LightCohort()
    co.tag = "E2_T1"
    co.ctx, co.cfg, co.sss = phase("scene", lambda: RD.make(co.tag))
    phase("capture", lambda: RD.capture(co.ctx))
    co.patches, co.recv = base.patches.copy(), base.recv.copy()
    co.source_patches = co.patches
    co.albedo = RD.t(co.ctx.mats.states[co.ctx.G.PMAT[co.recv]][:, [0, 8, 16]])
    lut = {int(patch): i for i, patch in enumerate(co.patches)}
    seed = proto["seed_base"] + RD.PRIMARY.index(base.tag) * 1207723

    def collect_banks():
        banks = []
        for index in range(proto["banks_per_half"]["er"]):
            bank = W.bank_geometry(co.ctx, co.recv, co.patches, seed + index * 172279)
            for key in ("rays", "sis", "sids"):
                del bank[key]
            banks.append(bank)
        return banks

    banks = phase("bank_half_a", collect_banks)
    dense = phase("dense_coupling", lambda: RD.Coupling(co, banks, 128, lut))
    bank = phase("native_relation_bank", lambda: RD.native_banks(co.ctx, co.recv, co.patches))
    native = phase("native_coupling", lambda: RD.Coupling(co, [bank], H.KA, lut))

    def rebind():
        geo = dict(src_f=L.spatial_nodes(co.ctx, co.source_patches, 7),
                   src_s=L.spatial_nodes(co.ctx, co.source_patches, 1),
                   out_f=L.spatial_nodes(co.ctx, co.patches, 3),
                   out_s=L.spatial_nodes(co.ctx, co.patches, 1))
        senders = {}
        features = {}
        for slot, model in original.snd.items():
            flags = model.fin, model.fout
            if flags not in features:
                fin, fout = flags
                features[flags] = L.t(L.spatial_features(geo["out_f" if fout else "out_s"],
                                                        geo["src_f" if fin else "src_s"]))
            spatial = features[flags]
            if torch.equal(spatial, model.Fs):
                senders[slot] = model
            else:
                updated = copy.copy(model)
                updated._buffers = dict(model._buffers, Fs=spatial)
                senders[slot] = updated
        chain = copy.copy(original)
        chain.co, chain.lut, chain.geo = co, lut, geo
        chain.cpl, chain.snd = {"dense": dense, "native": native}, senders
        return chain

    chain = phase("geometry_features_and_binding", rebind)
    return dict(co=co, ch=chain, g=base_state["g"], cd=dense, cn=native, nb=bank, lut=lut)


class ResidentNative:
    """Native E2 geometry state and explicit per-source table evaluation."""

    def __init__(self, ctx, model, patches, recv):
        self.ctx, self.model, self.recv = ctx, model, recv
        self.gs, _, self.f = RD.anchors(model, ctx)
        self.gen = RD.G.Gen117(model, "coarse")
        self.cache = self.gen.prepare(self.gs)
        self.sender_mask = torch.zeros(self.gs.N, device=RD.DEV)
        self.receiver_mask = torch.zeros_like(self.sender_mask)
        self.sender_mask[RD.t(patches, torch.long)] = 1
        self.receiver_mask[RD.t(recv, torch.long)] = 1

    def evaluate(self, cfg):
        gs, f = self.gs, self.f
        source = RD.native_scalar(RD.acquire(self.ctx, cfg), gs.N)
        outgoing = RD.native(f["a"], f["c"], source)
        y = torch.einsum("nmcr,nmc->ncr", f["c"], RD.communicate(gs, self.cache, outgoing))
        yc = torch.einsum("nmcr,nmc->ncr", f["c"], RD.communicate(gs, self.cache,
                          outgoing * self.sender_mask[:, None, None])) * self.receiver_mask[:, None, None]
        tail = RD.native_global(self.model, f, gs, source)

        def table(value):
            return torch.einsum("ndcr,ncr->ndc", f["a"], value)

        cohort = table(yc)
        return SimpleNamespace(
            s=source, table_all=table(y), rest=table(y - yc), tail=table(tail), coh=cohort,
            coh_rows=lambda: cohort[RD.t(self.recv, torch.long)],
        )
