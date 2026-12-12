"""WL126D Stage C0: source-distinguishable workload qualification.

A workload instance is a source configuration on a fixed sender cohort. Its
scalar projection is the native ECRO scalar source s[p, bin] (sum of the WL125B
source atoms per native address); its functional encoding is the WL125B
7x7x3x3 positive hat moment alpha[p, bin, 441]. The physical target T is the
set of receiver test functionals of the physical single-flight incident field
(diffuse spatial probes and the three receiver lobes, the WL126C/D actions),
evaluated on dense native-semantics banks that are fixed per geometry, so all
configurations share one quadrature (paired).

Families
  BEAM   collimated known incident fields on the actual E2 glossy panel
         (material 1) with the actual E2 BRDF; groups share bin and patch-mean
         irradiance (physical and native 16-point estimate), members differ by
         within-bin direction and spatial mask: exact scalar ambiguity, physical
         operator under constructed illumination.
  SYNTH  same sources, analytic narrow Phong response (known operator).
  BEAMD  same beam family on the E2 floor cohort (material 0) as the
         distributed / non-panel control.
  LIGHT  moved point light in E2 (real-scene-derived variation, visibility).
  SSS    moved point light for the N5 / N7 sphere (real-scene SSS variation).
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for label in ("ecro_dft126", "ecro_dft126c", "ecro_fs125b"):
    sys.path.insert(0, str(HERE.parent / label))

from ports126 import configure, json_write, npz_write  # noqa: E402
from data125a import read  # noqa: E402
from couple126 import PRIMARY, capture, make, receiver_selection  # noqa: E402
from physical126 import LANES, as_columns, rows, sampling  # noqa: E402
import source125b as SB  # noqa: E402
from source125b import PT, S, F, U, dr, mi  # noqa: E402
import pt86  # noqa: E402
from physical126d import HALF_STRIDE, KINDS, SPATIAL4, actions  # noqa: E402
from ports126 import dense  # noqa: E402

DEV = "cuda"
NB = 64
SRC_K = SB.K                      # 441 source hats per bin (7x7x3x3)
MASKS = ("full", "left", "right", "low", "high")
CHUNK_STRIDE = 4000037


def t(x, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.to(device=DEV, dtype=dtype)
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=DEV)


# Split lines chosen so that the 16 fixed native source points split exactly in proportion to
# area (9 / 7 points at a = 9/16, 6 / 10 points at b = 6/16; asserted in lit_scale): the
# physical patch-mean irradiance then equals the native scalar for every mask.
SPLIT_A, SPLIT_B = 9 / 16, 6 / 16
MASK_AREA = {"full": 1.0, "left": SPLIT_A, "right": 1 - SPLIT_A, "low": SPLIT_B, "high": 1 - SPLIT_B}


def mask_value(name, a, b):
    if name == "full":
        return torch.ones_like(a)
    if name == "left":
        return (a < SPLIT_A).to(a.dtype)
    if name == "right":
        return (a >= SPLIT_A).to(a.dtype)
    if name == "low":
        return (b < SPLIT_B).to(b.dtype)
    return (b >= SPLIT_B).to(b.dtype)


# --------------------------------------------------------------- geometry ---

def bank_geometry(ctx, recv, patches, seed):
    """couple126.trace_bank ray construction with the response deferred."""
    b, q = map(np.concatenate, zip(*(rows(ctx, p, 128, seed + j * 173, False)[:2] for j, p in enumerate(recv))))
    pid = np.repeat(recv, NB * 128)
    keep_ix, src, coord, sbin, rays, sis, sids = [], [], [], [], [], [], []
    for start in range(0, len(pid), LANES):
        section = slice(start, start + LANES)
        p = U(np.ascontiguousarray(pid[section], dtype=np.uint32))
        u, v, z, f = (F(np.ascontiguousarray(a, dtype=np.float32)) for a in q[section].T)
        tt, bv, n = ctx.patch_frame(p)
        point, nn, _ = ctx.patch_point(p, u, v)
        az = (2 * f - 1) * math.pi
        h = dr.sqrt(dr.maximum(1 - z * z, 0.))
        w = tt * (h * dr.cos(az)) + bv * (h * dr.sin(az)) + n * z
        ok = dr.dot(w, nn) > 1e-3
        ray = mi.Ray3f(point + 1e-4 * nn, w)
        si = ctx.scene.ray_intersect(ray, ok)
        valid = ok & si.is_valid() & (si.to_local(-w).z > 1e-6)
        sid = ctx.shape_id(si)
        hit, bins = ctx.patch_bin(si, sid, -w)
        hh, bb, vv = as_columns(hit, bins, valid).T.astype(np.int32)
        ix = np.flatnonzero(vv.astype(bool) & np.isin(hh, patches))
        if not len(ix):
            continue
        idx = U(ix.astype(np.uint32))
        gsi = dr.gather(mi.SurfaceInteraction3f, si, idx)
        gray = dr.gather(mi.Ray3f, ray, idx)
        gsid = dr.gather(U, sid, idx)
        gw = -gray.d
        gh = dr.gather(U, hit, idx)
        ta, bi, no = ctx.patch_frame(gh)
        a0, a1 = ctx.subcoord(gsi, gh)
        query = as_columns(a0, a1, dr.dot(gw, no), (dr.atan2(dr.dot(gw, bi), dr.dot(gw, ta)) + math.pi) / (2 * math.pi))
        query[:, :2] = query[:, :2].clip(0, 1)
        keep_ix.append(start + ix)
        src.append(hh[ix])
        coord.append(query)
        sbin.append(bb[ix])
        rays.append(gray)
        sis.append(gsi)
        sids.append(gsid)
    return dict(q=q, bn=b, ww=q[:, 2] * (2 * math.pi / (NB * 128)), hit=np.concatenate(keep_ix),
                src=np.concatenate(src), sq=np.concatenate(coord).astype(np.float32), sb=np.concatenate(sbin),
                rays=rays, sis=sis, sids=sids)


def sender_geometry(ctx, patches, per, seed, sss):
    """Physical sender queries on every cohort patch (WL126 physical126.sampling)."""
    out = dict(pid=[], q=[], b=[], rays=[], sis=[], sids=[], at=[])
    for j, p in enumerate(patches):
        b, q, _ = rows(ctx, p, per, seed + j * 47, False)
        ray, si, sid, active, bn = sampling(ctx, np.full(len(q), p, np.int32), q, sss)
        aa, beta = as_columns(active, bn).T
        keep = np.flatnonzero(aa.astype(bool) & (beta == b))
        idx = U(keep.astype(np.uint32))
        out["pid"].append(np.full(len(keep), p, np.int32))
        out["q"].append(q[keep].astype(np.float32))
        out["b"].append(b[keep])
        out["rays"].append(dr.gather(mi.Ray3f, ray, idx))
        out["sis"].append(dr.gather(mi.SurfaceInteraction3f, si, idx))
        out["sids"].append(dr.gather(U, sid, idx))
    for k in ("pid", "q", "b"):
        out[k] = np.concatenate(out[k])
    return out


class Flat:
    """One Dr.Jit array per part (half A, half B, sender): the gathered chunk rays are
    concatenated and re-intersected (deterministic; checked against the chunk hits)."""

    def __init__(self, ctx, rays, sis, sq, sids=None, keep_chunks=False):
        self.chunks = list(zip(rays, sis, sids)) if keep_chunks else None
        cols = lambda v: np.concatenate([as_columns(x.x, x.y, x.z) for x in v]) if v else np.zeros((0, 3), np.float32)
        o = cols([r.o for r in rays])
        d = cols([r.d for r in rays])
        p0 = cols([s_.p for s_ in sis])
        self.n = len(o)
        self.sq = np.concatenate(sq).astype(np.float32) if sq else np.zeros((0, 4), np.float32)
        assert len(self.sq) == self.n
        self.d = d
        if keep_chunks:                 # SSS sender queries: first_si points, not ray hits
            self.reintersection_error = None
            return
        self.ray = mi.Ray3f(mi.Point3f(*(F(np.ascontiguousarray(o[:, k])) for k in range(3))),
                            mi.Vector3f(*(F(np.ascontiguousarray(d[:, k])) for k in range(3))))
        self.si = ctx.scene.ray_intersect(self.ray)
        self.sid = ctx.shape_id(self.si)
        self.mid = dr.gather(U, ctx.SMAT, self.sid)
        p1 = as_columns(self.si.p.x, self.si.p.y, self.si.p.z)
        self.reintersection_error = float(np.abs(p1 - p0).max()) if self.n else 0.0
        assert self.reintersection_error < 1e-4, self.reintersection_error
        self.wi = self.si.to_local(-self.ray.d)
        dr.eval(self.si, self.sid, self.mid, self.wi)


# ---------------------------------------------------------------- oracles ---

def er_beam(ctx, fl, beam, E, mask):
    """Outgoing radiance of an ER surface lit by a known collimated field.

    E is the surface irradiance of the beam on the lit part of the patch. The
    pt86 closure returns f * cos(wo); L = f * E."""
    cl = pt86.CD.DrClosure83("ER", ctx.mats.states, fl.mid)
    wi = fl.wi
    wo = fl.si.to_local(mi.Vector3f(*[float(x) for x in beam]))
    ok = (wi.z > 1e-6) & (wo.z > 1e-6)
    wi = dr.select(ok, wi, mi.Vector3f(0, 0, 1))
    wo_s = dr.select(ok, wo, mi.Vector3f(0, 0, 1))
    f = cl.eval(wi, wo_s, ok)
    scale = dr.select(ok, dr.rcp(dr.maximum(wo_s.z, 1e-6)), 0.)
    val = t(as_columns(f.x * scale, f.y * scale, f.z * scale))
    m = mask_value(mask, t(fl.sq[:, 0]), t(fl.sq[:, 1]))
    return val * (E * m)[:, None]


def synthl_beam(sq, E, mask, albedo=0.5):
    """Known Lambertian response (diffuse control): independent of the within-bin direction."""
    m = mask_value(mask, t(sq[:, 0]), t(sq[:, 1]))
    return (albedo / math.pi * E * m)[:, None].expand(-1, 3).contiguous()


def lit_scale(ctx, mask):
    """Irradiance on the lit part (E / area) so that both the physical patch-mean irradiance and
    the 16-point native estimate equal E for every mask."""
    m = mask_value(mask, t(ctx.u_src_np[0, 0]), t(ctx.u_src_np[1, 0]))
    area = MASK_AREA[mask]
    assert abs(float(m.sum()) / len(m) - area) < 1e-6, (mask, float(m.sum()))
    return 1.0 / area


def synth_beam(fl, normal, beam, E, mask, exponent=200.0, albedo=0.5):
    """Known narrow Phong response about the mirror direction of the beam."""
    wo = -t(fl.d)
    n = t(normal)
    wl = t(beam)
    r = 2 * (n @ wl) * n - wl
    c = (wo @ r).clamp_min(0)
    f = albedo * (exponent + 2) / (2 * math.pi) * c.pow(exponent) * ((wo @ n) > 1e-6).to(c.dtype)
    m = mask_value(mask, t(fl.sq[:, 0]), t(fl.sq[:, 1]))
    return (f * E * m)[:, None].expand(-1, 3).contiguous()


def er_light(ctx, ray, cfg, seed):
    n = dr.width(ray)
    light = PT.Lights(cfg)
    sd = mi.UInt64(seed)
    rng = mi.PCG32(size=n, initstate=sd)
    values, _ = ctx.trace(ray, n, rng, sd, "ER", 1, light, "cam", plain=True)
    return t(as_columns(*(values[f"tot{c}"] for c in range(3))))


def reference_sender_batched(ctx, raydata, light_cfg, draws, seed, limit=1 << 21):
    """ecro125.reference_sender with a lane budget of 2^21 instead of 2^18 per launch.

    Same pinned one-event labels (two independent halves, seed + i*1000003 + start*131,
    PCG32 initseq = lane): identical expectation, different stream assignment, ~10x faster."""
    import ecro125 as E125
    light = E125.PT.Lights(light_cfg)
    loc = raydata.loc
    sid = np.asarray(raydata.sid)[loc]
    sphere = sid == E125.S.SID_SPHERE
    r = []
    violation = np.zeros(2)
    for i in range(2):
        result = np.zeros((len(loc), 3), np.float32)
        for which, count in ((~sphere, 1), (sphere, draws)):
            at = np.flatnonzero(which)
            if not len(at):
                continue
            max_repeat = max(1, limit // len(at))
            labels = np.zeros((len(at), 3), np.float32)
            for start in range(0, count, max_repeat):
                nr = min(max_repeat, count - start)
                idx = U(np.tile(loc[at].astype(np.uint32), nr))
                si = dr.gather(mi.SurfaceInteraction3f, raydata.si, idx)
                ray = dr.gather(mi.Ray3f, raydata.ray, idx)
                n = len(at) * nr
                sd = mi.UInt64(seed + i * 1000003 + start * 131)
                rng = mi.PCG32(size=n, initstate=sd, initseq=dr.arange(mi.UInt64, n))
                values, _ = ctx.trace112(ray, n, rng, sd, 1, light, "cam", first=si, first_ok=dr.full(mi.Bool, True, n))
                rgb = as_columns(*(values[f"e1{c}"] for c in range(3))).reshape(nr, len(at), 3)
                labels += rgb.sum(0)
                violation += [float(dr.sum(values[k])[0]) for k in ("bad_origin", "bad_floor")]
            result[at] = labels / count
        r.append(result)
    return np.stack(r), violation


def sss_light(ctx, ray, si, sid, cfg, draws, seed):
    n = dr.width(ray)
    desc = SimpleNamespace(ray=ray, si=si, sid=sid, loc=np.arange(n, dtype=np.int32))
    value, viol = reference_sender_batched(ctx, desc, cfg, draws, seed)
    assert not np.any(viol), viol
    return t(value.mean(0)), t(value)


# ---------------------------------------------------------------- sources ---

def beam_atoms(ctx, patches, beam, E, mask):
    """WL125B-format atoms of a collimated field on the cohort's 16 source points."""
    a = t(ctx.u_src_np[0, 0])
    b = t(ctx.u_src_np[1, 0])
    m = mask_value(mask, a, b)
    weight = m / m.sum().clamp_min(1e-12)                       # patch-mean irradiance = E
    PTB = np.asarray(ctx.PTB).reshape(-1, 21)
    slots, uvs, powers = [], [], []
    for p in patches:
        tt, bv, n = (t(PTB[p, k:k + 3]) for k in (9, 12, 15))
        w = t(beam)
        z, x, y = float(w @ n), float(w @ tt), float(w @ bv)
        iz = min(max(int(math.floor(z * S.NZ)), 0), S.NZ - 1)
        ph = (math.atan2(y, x) + math.pi) / (2 * math.pi) * S.NPHI
        ip = min(max(int(math.floor(ph)), 0), S.NPHI - 1)
        cz = min(max(z * S.NZ - iz, 0.), 1.)
        cp = min(max(ph - ip, 0.), 1.)
        n16 = len(a)
        slots.append(torch.full((n16,), p * NB + iz * S.NPHI + ip, dtype=torch.long, device=DEV))
        uvs.append(torch.stack((a, b, torch.full_like(a, cz), torch.full_like(a, cp)), -1))
        powers.append((E * weight)[:, None].expand(-1, 3))
    return torch.cat(slots), torch.cat(uvs), torch.cat(powers)


def light_atoms(ctx, cfg, patches):
    src = SB.acquire(ctx, cfg)
    keep = torch.isin(src.slot // NB, t(patches, torch.long))
    return src.slot[keep], src.uv[keep], src.power[keep]


def encode_local(slot, uv, power, patches):
    """WL125B encode() restricted to the cohort: alpha [P, 64, 441, 3] and s [P, 64, 3]."""
    lut = torch.full((int(max(patches)) + 1,), -1, dtype=torch.long, device=DEV)
    lut[t(patches, torch.long)] = torch.arange(len(patches), device=DEV)
    local = lut[slot // NB] * NB + slot % NB
    assert bool((local >= 0).all())
    index, value = SB.features(uv)
    alpha = torch.zeros(len(patches) * NB * SRC_K, 3, device=DEV)
    alpha.index_add_(0, (local[:, None] * SRC_K + index).flatten(), (value[..., None] * power[:, None]).reshape(-1, 3))
    s = torch.zeros(len(patches) * NB, 3, device=DEV).index_add_(0, local, power)
    return alpha.reshape(len(patches), NB, SRC_K, 3), s.reshape(len(patches), NB, 3)


# ---------------------------------------------------------- target actions ---

class Targets:
    """Linear receiver test functionals of the incident hit values of a half.

    T[r, j, c] = sum_s M[r, s, j] y[r, s, c] * albedo[r, c]: j = four bilinear
    diffuse probes (single cosine, albedo / pi) and the three normalised receiver
    lobes, exactly the physical126d.actions functionals (checked in the dev smoke)."""

    def __init__(self, banks, recv, albedo):
        self.n = len(recv)
        self.m = len(banks)
        q = np.concatenate([bk["q"].reshape(self.n, -1, 4) for bk in banks], 1)
        w = np.concatenate([bk["ww"].reshape(self.n, -1) for bk in banks], 1) / self.m
        self.q, self.w = t(q), t(w)
        per = NB * 128
        hit_r, hit_c = [], []
        for k, bk in enumerate(banks):
            hit_r.append(bk["hit"] // per)
            hit_c.append(k * per + bk["hit"] % per)
        self.hit_r = t(np.concatenate(hit_r), torch.long)
        self.hit_c = t(np.concatenate(hit_c), torch.long)
        self.albedo = albedo
        weights = []
        for i in range(self.n):
            qi, wi = self.q[i], self.w[i]
            probe = dense(qi, torch.zeros(len(qi), dtype=torch.long, device=DEV), SPATIAL4)   # [S,4]
            u, v, z, pp = qi.unbind(-1)
            phi = pp * 2 * math.pi - math.pi
            lobes = [
                torch.exp(-((z - 0.58) / 0.11).square() - ((phi - 0.44) / 0.22).square()),
                torch.exp(-((z - 0.72) / 0.045).square() - ((phi - 0.31) / 0.10).square()),
                (u < 0.25 + 0.42 * v).to(qi.dtype) * torch.exp(-((z - 0.53) / 0.12).square() - ((phi - 0.23) / 0.16).square()),
            ]
            cols = [probe * wi[:, None] / math.pi]
            for lobe in lobes:
                m_ = wi * lobe
                cols.append((m_ / m_.sum().clamp_min(1e-30))[:, None])
            weights.append(torch.cat(cols, 1))                                   # [S,7]
        self.M = torch.stack(weights)                                            # [n,S,7]
        self.Mh = self.M[self.hit_r, self.hit_c]                                 # [H,7]

    def full(self, values):
        y = torch.zeros(self.n, self.q.shape[1], 3, device=DEV)
        y[self.hit_r, self.hit_c] = values
        return y

    def __call__(self, values):
        out = torch.zeros(self.n, 7, 3, device=DEV, dtype=torch.float64)
        out.index_add_(0, self.hit_r, (self.Mh[:, :, None] * values[:, None, :]).double())
        return (out * self.albedo[:, None, :].double()).float().reshape(self.n, 21)

    def reference(self, values):
        """physical126d.actions on the dense field (equivalence check)."""
        y = self.full(values)
        rows_ = []
        for i in range(self.n):
            a = actions(self.q[i], y[i], self.w[i], self.albedo[i])
            rows_.append(torch.cat([a["diffuse"].reshape(-1)] + [a[k].reshape(-1) for k in KINDS[1:]]))
        return torch.stack(rows_)


# ----------------------------------------------------------------- driver ---

class Cohort:
    def __init__(self, tag, cohort, proto, dev):
        self.tag = tag
        self.ctx, self.cfg, self.sss = make(tag)
        capture(self.ctx)
        hit, _, _ = self.ctx.state_rays()
        meta = json.loads(str(read(Path(proto["physical_root"]) / "physical" / f"{tag}.npz")["meta"]))
        groups = meta["groups"]
        stress_name = "sphere" if self.sss else "panel"
        stress = np.asarray(groups[stress_name])
        broad = np.concatenate([np.asarray(v) for k, v in groups.items() if k != stress_name])
        recv = receiver_selection(self.ctx, hit, {"stress": stress, "opaque": broad})
        self.patches = np.sort(stress if cohort == "stress" else broad)
        # one-event SSS exitance at the cohort depends on irradiance anywhere on the sphere
        self.source_patches = (np.arange(self.ctx.G.SBASE, self.ctx.G.N) if self.sss else self.patches)
        self.recv = recv[cohort]
        self.albedo = t(self.ctx.mats.states[self.ctx.G.PMAT[self.recv]][:, [0, 8, 16]])
        m = proto["dev_banks"] or proto["banks_per_half"]["sss" if self.sss else "er"]
        base = (proto["dev_seed_base"] if dev else proto["seed_base"]) + PRIMARY.index(tag) * 1207723 + \
            (0 if cohort == "stress" else 137743)
        self.halves = []
        for h in range(2):
            banks = [bank_geometry(self.ctx, self.recv, self.patches, base + h * HALF_STRIDE + k * 172279) for k in range(m)]
            self.halves.append(dict(banks=banks, targets=Targets(banks, self.recv, self.albedo)))
        self.sender = sender_geometry(self.ctx, self.patches, proto["sender_queries_per_bin"],
                                      base + 7733299, self.sss)
        self.parts = []
        for h in self.halves:
            bk = h["banks"]
            sq = []
            for b_ in bk:
                ofs = np.cumsum([0] + [dr.width(r) for r in b_["rays"]])
                sq.extend(b_["sq"][ofs[i]:ofs[i + 1]] for i in range(len(b_["rays"])))
            self.parts.append(Flat(self.ctx, [r for b_ in bk for r in b_["rays"]],
                                   [x for b_ in bk for x in b_["sis"]], sq))
            for b_ in bk:                                   # chunk structures are no longer needed
                b_.pop("rays"), b_.pop("sis"), b_.pop("sids")
        sg = self.sender
        self.parts.append(Flat(self.ctx, sg["rays"], sg["sis"],
                               np.split(sg["q"], np.cumsum([dr.width(r) for r in sg["rays"]])[:-1]),
                               sids=sg["sids"], keep_chunks=self.sss))
        for k in ("rays", "sis", "sids"):
            sg.pop(k)
        PTB = np.asarray(self.ctx.PTB).reshape(-1, 21)
        self.normal = PTB[self.patches[0], 15:18].astype(np.float32)
        self.frames = PTB[self.patches, 9:18].reshape(-1, 3, 3)

    def values(self, kind, cfg, seed=0, draws=128):
        """Incident hit values for both halves and sender-query values (one Dr.Jit array per part;
        part p uses seed + p * CHUNK_STRIDE, beyond reference_sender's internal stream window)."""
        out = []
        for part, fl in enumerate(self.parts):
            sd = seed + part * CHUNK_STRIDE
            if fl.n == 0:
                out.append(torch.zeros(0, 3, device=DEV))
            elif kind in ("beam", "synth", "synthl"):
                e_lit = cfg["E"] * lit_scale(self.ctx, cfg["mask"])
                if kind == "beam":
                    out.append(er_beam(self.ctx, fl, cfg["beam"], e_lit, cfg["mask"]))
                elif kind == "synth":
                    out.append(synth_beam(fl, self.normal, cfg["beam"], e_lit, cfg["mask"]))
                else:
                    out.append(synthl_beam(fl.sq, e_lit, cfg["mask"]))
            elif kind == "light":
                out.append(er_light(self.ctx, fl.ray, cfg["lights"], sd))
            elif fl.chunks is not None:
                out.append(torch.cat([sss_light(self.ctx, r, si, sid, cfg["lights"], draws,
                                                sd + (k + 1) * 4096 * CHUNK_STRIDE)[0]
                                      for k, (r, si, sid) in enumerate(fl.chunks)]))
            else:
                out.append(sss_light(self.ctx, fl.ray, fl.si, fl.sid, cfg["lights"], draws, sd)[0])
        return out[:2], out[2]

    def sources(self, kind, cfg):
        if kind in ("beam", "synth", "synthl"):
            slot, uv, power = beam_atoms(self.ctx, self.source_patches, cfg["beam"], cfg["E"], cfg["mask"])
        else:
            slot, uv, power = light_atoms(self.ctx, cfg["lights"], self.source_patches)
        return slot, uv, power

    def geometry_digest(self):
        """sha256 of the bank geometry of each half (regeneration check for later stages)."""
        import hashlib
        out = []
        for h in self.halves:
            d = hashlib.sha256()
            for bk in h["banks"]:
                for key in ("hit", "src", "sq", "sb"):
                    d.update(np.ascontiguousarray(bk[key]).tobytes())
            out.append(d.hexdigest())
        return out


# --------------------------------------------------------------- families ---

OFFSETS = (1 / 6, 1 / 2, 5 / 6)
PANEL_BINS = [(2, 12), (2, 13), (2, 14), (2, 2), (2, 3), (2, 4),
              (3, 12), (3, 13), (3, 14), (3, 15), (3, 0), (3, 1), (3, 6), (3, 7), (3, 8)]
FLOOR_BINS = [(0, 1), (0, 2), (0, 3), (0, 5), (0, 10), (1, 1), (1, 2), (1, 3), (1, 5), (1, 10)]


def held_bins(bins):
    """Every fifth bin in native order starting at the third: fixed before evidence."""
    order = sorted(bins, key=lambda x: x[0] * S.NPHI + x[1])
    return set(order[2::5])


def beam_configs(frame, bins, E=1.0):
    """Groups = native bin; members = 3 x 3 within-bin directions x 5 spatial masks."""
    tt, bv, n = frame
    hb = held_bins(bins)
    out = []
    for iz, ip in bins:
        for i, cz in enumerate(OFFSETS):
            for j, cp in enumerate(OFFSETS):
                z = (iz + cz) / S.NZ
                ph = (ip + cp) * 2 * math.pi / S.NPHI - math.pi
                r = math.sqrt(max(1 - z * z, 0.0))
                w = tt * (r * math.cos(ph)) + bv * (r * math.sin(ph)) + n * z
                w = w / np.linalg.norm(w)
                split = "held_bin" if (iz, ip) in hb else ("held_member" if (i + j) % 3 == 1 else "train")
                for mask in MASKS:
                    out.append(dict(group=int(iz * S.NPHI + ip), split=split, beam=[float(x) for x in w],
                                    E=E, mask=mask, offset=[i, j]))
    return out


def inside_scene(ctx, pos, clearance):
    g = ctx.G
    p = np.asarray(pos, np.float64)
    if not (-1.9 < p[0] < 1.9 and -1.9 < p[1] < 1.9 and 0.15 < p[2] < 2.85):
        return False
    for b in ("A", "B"):
        if b in g.g:
            c, axes, h = g.obb(b, pad=clearance)
            if np.all(np.abs(axes @ (p - c)) < h):
                return False
    if np.linalg.norm(p - np.asarray(g.SC)) < g.SR + clearance:
        return False
    return True


def light_configs(ctx, base_cfg, lo, hi, n, n_held, seed, clearance=0.2):
    eng = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed)
    out = []
    while len(out) < n:
        x = eng.draw(1).numpy()[0]
        pos = [float(lo[k] + (hi[k] - lo[k]) * x[k]) for k in range(3)]
        if not inside_scene(ctx, pos, clearance):
            continue
        light = dict(base_cfg[0])
        light["pos"] = pos
        out.append(dict(group=len(out), split="held" if len(out) >= n - n_held else "train", lights=[light]))
    return out


# -------------------------------------------------------------------- run ---

def run_family(co, name, kind, configs, draws, seed0, log_every=50):
    t0 = time.perf_counter()
    n, C = len(co.recv), len(configs)
    T = np.zeros((C, 2, n, 21), np.float32)
    s_all = np.zeros((C, len(co.source_patches), NB, 3), np.float32)
    slots, uvs, powers, offs = [], [], [], [0]
    sender, hits = [], []
    for c, cfg in enumerate(configs):
        halves, snd = co.values(kind, cfg, seed=seed0 + c * 7919, draws=draws)
        for h in range(2):
            T[c, h] = co.halves[h]["targets"](halves[h]).cpu().numpy()
        slot, uv, power = co.sources(kind, cfg)
        _, s = encode_local(slot, uv, power, co.source_patches)
        s_all[c] = s.cpu().numpy()
        slots.append(slot.cpu().numpy().astype(np.int32))
        uvs.append(uv.cpu().numpy().astype(np.float32))
        powers.append(power.cpu().numpy().astype(np.float32))
        offs.append(offs[-1] + len(slot))
        sender.append(snd.cpu().numpy().astype(np.float32))
        if kind == "sss":
            hits.append([x.cpu().numpy().astype(np.float32) for x in halves])
        if (c + 1) % log_every == 0 or c + 1 == C:
            print(name, c + 1, "/", C, round(time.perf_counter() - t0, 1), "s", flush=True)
    out = dict(T=T, s=s_all, slot=np.concatenate(slots), uv=np.concatenate(uvs), power=np.concatenate(powers),
               atom_offsets=np.asarray(offs, np.int64), sender=np.stack(sender),
               sender_pid=co.sender["pid"], sender_q=co.sender["q"], sender_b=co.sender["b"],
               patches=co.patches, source_patches=co.source_patches, recv=co.recv,
               albedo=co.albedo.cpu().numpy(), geometry_digest=np.asarray(co.geometry_digest()))
    if hits:
        out["hits_a"] = np.stack([h[0] for h in hits])
        out["hits_b"] = np.stack([h[1] for h in hits])
    return out, time.perf_counter() - t0


# ---------------------------------------------------------- qualification ---

COLS = {"diffuse": slice(0, 12), "shifted": slice(12, 15), "narrow": slice(15, 18), "correlated": slice(18, 21),
        "directional": slice(12, 21), "all": slice(0, 21)}


def pooled_rel(pred, ref, cols):
    return float(np.abs(pred[..., cols] - ref[..., cols]).sum() / max(np.abs(ref[..., cols]).sum(), 1e-30))


def alpha_gram(data, patches, chunk=65536):
    """Gram matrix (float64) of the flattened functional encodings alpha [C, P*64*441*3]."""
    offs = data["atom_offsets"]
    idx, val = [], []
    for c in range(len(offs) - 1):
        k = slice(offs[c], offs[c + 1])
        alpha, _ = encode_local(t(data["slot"][k], torch.long), t(data["uv"][k]), t(data["power"][k]), patches)
        flat = alpha.reshape(-1)
        nz = flat.nonzero().squeeze(1)
        idx.append(nz)
        val.append(flat[nz])
    cols = torch.unique(torch.cat(idx))
    X = torch.zeros(len(idx), len(cols), device=DEV)
    for c in range(len(idx)):
        X[c, torch.searchsorted(cols, idx[c])] = val[c]
    return gram(X, chunk), int(len(cols))


def gram(X, chunk=65536):
    G = torch.zeros(len(X), len(X), device=DEV, dtype=torch.float64)
    for j in range(0, X.shape[1], chunk):
        x = X[:, j:j + chunk].double()
        G += x @ x.T
    return G


def ridge_gram(G, Y, tr, te, folds=5, grid=tuple(10.0 ** np.arange(-6, 3))):
    """Dual ridge with intercept on a Gram matrix; lambda (relative to the mean centred kernel
    diagonal) by K-fold cross-validation inside the training configurations."""
    Y = Y.double()

    floor = 1e-12 * float(G.diagonal().mean().clamp_min(1e-30))

    def fit(a, b, lam):
        Gaa, Gba = G[a][:, a], G[b][:, a]
        ra, mm = Gaa.mean(1), Gaa.mean()
        K = Gaa - ra[:, None] - ra[None, :] + mm
        B = Gba - Gba.mean(1)[:, None] - ra[None, :] + mm
        my = Y[a].mean(0)
        scale = float(K.diagonal().mean())
        if scale <= floor:              # inputs identical across the training rows: intercept only
            return my.expand(len(b), -1).clone()
        coef = torch.linalg.solve(K + lam * scale * torch.eye(len(K), device=DEV, dtype=K.dtype), Y[a] - my)
        return B @ coef + my

    tr = torch.as_tensor(np.flatnonzero(tr), device=DEV)
    te = torch.as_tensor(np.flatnonzero(te), device=DEV)
    folds = max(2, min(folds, len(tr)))
    fold_of = torch.as_tensor(np.random.default_rng(1267599).permutation(len(tr)) % folds, device=DEV)
    best, best_err = None, float("inf")
    for lam in grid:
        num = den = 0.0
        for f in range(folds):
            k = fold_of == f
            if not k.any() or k.all():
                continue
            pred = fit(tr[~k], tr[k], lam)
            num += float((pred - Y[tr[k]]).abs().sum())
            den += float(Y[tr[k]].abs().sum())
        if num / max(den, 1e-30) < best_err:
            best, best_err = lam, num / max(den, 1e-30)
    return fit(tr, te, best).float(), best, best_err


def subgroup_stats(T, keys):
    """Statistics over subgroups of held configurations that share the native scalar.

    keys: one hashable subgroup key per configuration (None = excluded). Returns pooled pairwise
    relative differences per half (sum over subgroups and member pairs of the receiver-pooled L1
    difference / sum of the pair mean L1 norms), the scalar ambiguity floor on half-mean targets
    (L1 deviation from the subgroup median, pooled), the cross-half floor (half-A median, half-B
    deviations / half-B norm) and the median over subgroups of the max-pairwise ratio."""
    Tm = T.mean(1)
    out = {}
    uniq = sorted({k for k in keys if k is not None})
    for kind, v in COLS.items():
        pr_num, pr_den = [0.0, 0.0], [0.0, 0.0]
        fl_num = fl_den = xf_num = xf_den = 0.0
        ratios = []
        for key in uniq:
            m = np.asarray([k == key for k in keys])
            if m.sum() < 2:
                continue
            for h in range(2):
                X = T[m, h][..., v]
                d = np.abs(X[:, None] - X[None, :]).sum((2, 3))
                nrm = np.abs(X).sum((1, 2))
                iu = np.triu_indices(len(X), 1)
                pr_num[h] += float(d[iu].sum())
                pr_den[h] += float(((nrm[:, None] + nrm[None, :]) / 2)[iu].sum())
            Xm = Tm[m][..., v]
            fl_num += float(np.abs(Xm - np.median(Xm, 0)).sum())
            fl_den += float(np.abs(Xm).sum())
            xa, xb = T[m, 0][..., v], T[m, 1][..., v]
            xf_num += float(np.abs(xb - np.median(xa, 0)).sum())
            xf_den += float(np.abs(xb).sum())
            d = np.abs(Xm[:, None] - Xm[None, :]).sum((2, 3))
            ratios.append(float(d.max() / max(np.abs(Xm).sum((1, 2)).mean(), 1e-30)))
        out[kind] = dict(range_pooled_a=pr_num[0] / max(pr_den[0], 1e-30), range_pooled_b=pr_num[1] / max(pr_den[1], 1e-30),
                         floor=fl_num / max(fl_den, 1e-30), floor_crosshalf=xf_num / max(xf_den, 1e-30),
                         max_pair_ratio_median=float(np.median(ratios)) if ratios else None, subgroups=len(ratios))
    return out


def qualify(data, configs, exact):
    T = data["T"]
    C, _, n, _ = T.shape
    Tm = T.mean(1)
    split = np.asarray([c["split"] for c in configs])
    group = np.asarray([c["group"] for c in configs])
    held = split != "train"
    out = dict(configs=int(C), held=int(held.sum()))
    out["precision"] = {k: pooled_rel(T[held, 0], T[held, 1], v) for k, v in COLS.items()}
    per = np.asarray([[pooled_rel(T[c, 0], T[c, 1], v) for k, v in COLS.items()] for c in range(C)])
    out["precision_per_config"] = {k: dict(median=float(np.median(per[held, i])), p95=float(np.percentile(per[held, i], 95)))
                                   for i, k in enumerate(COLS)}
    out["magnitude"] = {k: float(np.abs(Tm[held][..., v]).mean()) for k, v in COLS.items()}
    if exact:
        s = data["s"]
        dev = 0.0
        for g in np.unique(group):
            sg = s[group == g]
            dev = max(dev, float(np.abs(sg - sg[:1]).max() / max(np.abs(sg).max(), 1e-30)))
        out["exact_scalar_deviation"] = dev
        hk = lambda f: [f(c) if c["split"] != "train" else None for c in configs]
        out["subgroups"] = {
            # every held member of an address group (directions and masks vary)
            "address": subgroup_stats(T, hk(lambda c: c["group"])),
            # fixed address and mask: only the within-bin direction varies
            "direction": subgroup_stats(T, hk(lambda c: (c["group"], c["mask"]))),
            # fixed address and within-bin direction: only the spatial mask varies
            "mask": subgroup_stats(T, hk(lambda c: (c["group"], tuple(c["offset"])))),
        }
    # linear witnesses: train on half A of train configurations, score held configurations against half B
    Ga, cols = alpha_gram(data, data["source_patches"])
    Gs = gram(t(data["s"].reshape(C, -1)))
    Ya = t(T[:, 0].reshape(C, -1))
    tr = ~held
    wit = {"functional_columns": cols}
    for label, G in (("functional_alpha", Ga), ("scalar_s", Gs)):
        for sp in sorted(set(split[held])):
            if sp == "held_bin":
                wit.setdefault(label, {})[sp] = "not applicable: unseen address columns are orthogonal to every training row"
                continue
            te = split == sp
            pred, lam, cv = ridge_gram(G, Ya, tr, te)
            P = pred.cpu().numpy().reshape(-1, n, 21)
            wit.setdefault(label, {})[sp] = dict(lam=lam, cv_train=cv,
                                                 **{k: pooled_rel(P, T[te, 1], v) for k, v in COLS.items()})
    out["linear_witness"] = wit
    return out


# ------------------------------------------------------------------- main ---

FAMILIES = {
    "BEAM": dict(tag="E2_T0", cohort="stress", kind="beam", gen="panel", exact=True),
    "SYNTH": dict(tag="E2_T0", cohort="stress", kind="synth", gen="panel", exact=True),
    "SYNTHL": dict(tag="E2_T0", cohort="stress", kind="synthl", gen="panel", exact=True),
    "BEAMD": dict(tag="E2_T0", cohort="opaque", kind="beam", gen="floor", exact=True),
    "LIGHT": dict(tag="E2_T0", cohort="stress", kind="light", gen="light", exact=False),
    "SSS_N5": dict(tag="N5", cohort="stress", kind="sss", gen="light", exact=False),
    "SSS_N7": dict(tag="N7", cohort="stress", kind="sss", gen="light", exact=False),
}
DIRECTIONAL = ("shifted", "narrow", "correlated")


def generate(co, fam, proto):
    spec = FAMILIES[fam]
    if spec["gen"] in ("panel", "floor"):
        PTB = np.asarray(co.ctx.PTB).reshape(-1, 21)
        frame = tuple(PTB[co.patches[0], k:k + 3].astype(np.float64) for k in (9, 12, 15))
        frames = PTB[co.patches, 9:18]
        assert np.allclose(frames, frames[:1], atol=1e-6), "beam families need one shared patch frame"
        return beam_configs(frame, PANEL_BINS if spec["gen"] == "panel" else FLOOR_BINS, proto["beam_E"])
    lc = proto["light_families"][spec["tag"]]
    base = np.asarray(co.cfg[0]["pos"], np.float64)
    lo = np.asarray(lc["lo"]) if "lo" in lc else base - lc["half"]
    hi = np.asarray(lc["hi"]) if "hi" in lc else base + lc["half"]
    return light_configs(co.ctx, co.cfg, lo, hi, lc["configs"], lc["held"], lc["sobol_seed"], lc["clearance"])


def subsample(configs, n):
    """Development smoke: the first n configurations of each split."""
    out, seen = [], {}
    for c in configs:
        if seen.get(c["split"], 0) < n:
            out.append(c)
            seen[c["split"]] = seen.get(c["split"], 0) + 1
    return out


def targets_equivalence(co):
    """Fast functionals vs physical126d.actions on random positive hit values (max over kinds)."""
    g = torch.Generator(device=DEV).manual_seed(1267598)
    worst = {}
    for h in co.halves:
        tg = h["targets"]
        y = torch.rand(len(tg.hit_r), 3, device=DEV, generator=g)
        a, b = tg(y), tg.reference(y)
        for k, v in COLS.items():
            if k in ("directional", "all"):
                continue
            e = float((a[:, v] - b[:, v]).abs().sum() / b[:, v].abs().sum().clamp_min(1e-30))
            worst[k] = max(worst.get(k, 0.0), e)
    return worst


def decide_c0(stats, proto):
    invalid = [f"missing {f}" for f in FAMILIES if f not in stats]
    for f, st in stats.items():
        if FAMILIES[f]["exact"] and st["exact_scalar_deviation"] > 1e-5:
            invalid.append(f"{f} scalar not exactly shared within groups ({st['exact_scalar_deviation']:.2e})")
        if max(st["targets_equivalence"].values()) > 1e-4:
            invalid.append(f"{f} target functional mismatch ({st['targets_equivalence']})")
    control = {}
    if "SYNTHL" in stats:
        control = {k: v["floor"] for k, v in stats["SYNTHL"]["subgroups"]["direction"].items()}
        if max(control.values()) > 1e-4:
            invalid.append(f"SYNTHL direction-only floor {control} (direction-free control carries direction)")
    kinds = {}
    for f, st in stats.items():
        rows_ = {}
        for k in ("diffuse",) + DIRECTIONAL:
            r = dict(precision=st["precision"][k], qualified=st["precision"][k] <= 0.10)
            if FAMILIES[f]["exact"]:
                d = st["subgroups"]["direction"][k]
                r.update(direction_range_a=d["range_pooled_a"], direction_range_b=d["range_pooled_b"],
                         direction_floor=d["floor"], mask_floor=st["subgroups"]["mask"][k]["floor"],
                         address_floor=st["subgroups"]["address"][k]["floor"])
                r["direction_distinguishable"] = bool(r["qualified"] and min(d["range_pooled_a"], d["range_pooled_b"]) >= 0.10
                                                      and d["floor"] >= 2 * st["precision"][k])
            rows_[k] = r
        kinds[f] = rows_
    beam = [k for k in DIRECTIONAL if kinds.get("BEAM", {}).get(k, {}).get("direction_distinguishable")]
    real = [f for f in ("LIGHT", "SSS_N5", "SSS_N7") if any(kinds.get(f, {}).get(k, {}).get("qualified") for k in DIRECTIONAL)]
    if invalid:
        outcome = "INVALID_EXPERIMENT"
    elif not beam or not real:
        outcome = "WORKLOAD_UNQUALIFIED"
    else:
        outcome = "QUALIFIED"
    informative = {f: {sp: {k: dict(functional=v[k], scalar=stats[f]["linear_witness"]["scalar_s"][sp][k])
                            for k in ("diffuse",) + DIRECTIONAL}
                       for sp, v in stats[f]["linear_witness"]["functional_alpha"].items() if isinstance(v, dict)}
                   for f in stats}
    return dict(outcome=outcome, invalid=invalid, beam_direction_distinguishable_kinds=beam,
                real_scene_qualified_directional=real, synthl_direction_control=control, estimands=kinds,
                linear_witness_held=informative)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--protocol", type=Path, default=HERE / "protocol126D.json")
    p.add_argument("--families", nargs="+", default=list(FAMILIES))
    p.add_argument("--dev-banks", type=int, default=0)
    p.add_argument("--dev-configs", type=int, default=0, help="development smoke: configurations per split")
    a = p.parse_args()
    configure()
    proto = json.loads(a.protocol.read_text())["stageC0"]
    dev = bool(a.dev_banks or a.dev_configs)
    proto["dev_banks"] = a.dev_banks
    import hashlib
    run = dict(dev=dev, dev_banks=a.dev_banks, dev_configs=a.dev_configs, banks_per_half=proto["banks_per_half"],
               seed_base=proto["seed_base"], dev_seed_base=proto["dev_seed_base"], half_stride=HALF_STRIDE,
               chunk_stride=CHUNK_STRIDE,
               protocol_sha256=hashlib.sha256(json.dumps(json.loads(a.protocol.read_text())["stageC0"],
                                                         sort_keys=True).encode()).hexdigest(),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.root.mkdir(parents=True, exist_ok=True)
    cohorts = {}
    stats = {}
    for fam in a.families:
        spec = FAMILIES[fam]
        stat_path = a.root / f"c0_{fam}.json"
        if stat_path.exists():
            old = json.loads(stat_path.read_text())
            assert old["run"] == run, f"{stat_path} from a different run configuration"
            stats[fam] = old
            continue
        key = (spec["tag"], spec["cohort"])
        if key not in cohorts:
            cohorts[key] = Cohort(spec["tag"], spec["cohort"], proto, dev)
        co = cohorts[key]
        configs = generate(co, fam, proto)
        if a.dev_configs:
            configs = subsample(configs, a.dev_configs)
        fam_seed = (proto["dev_seed_base"] if dev else proto["seed_base"]) + list(FAMILIES).index(fam) * 104729
        eq = targets_equivalence(co)
        data, seconds = run_family(co, fam, spec["kind"], configs, proto["sss_draws"], fam_seed)
        npz_write(a.root / f"c0_{fam}.npz", **data, configs=np.asarray(json.dumps(configs)))
        st = qualify(data, configs, spec["exact"])
        st.update(run=run, family=fam, spec=spec, seconds=seconds, targets_equivalence=eq,
                  receivers=[int(x) for x in co.recv], patches=[int(x) for x in co.patches],
                  source_patches=[int(x) for x in co.source_patches], geometry_digest=co.geometry_digest(),
                  configs_by_split={sp: sum(c["split"] == sp for c in configs) for sp in sorted({c["split"] for c in configs})})
        json_write(stat_path, st)
        stats[fam] = st
        print(fam, "done", round(seconds, 1), "s", {k: round(v, 3) for k, v in st["precision"].items()}, flush=True)
    if not dev and set(a.families) == set(FAMILIES):
        json_write(a.root / "decision_stageC0.json", decide_c0(stats, proto))
    print("Stage C0 finished", flush=True)


if __name__ == "__main__":
    main()
