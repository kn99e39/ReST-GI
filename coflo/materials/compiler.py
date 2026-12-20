"""Learned material compiler of a family: descriptor -> ER closure (the intrinsic learned response, brief E).

The compiler is an MLP from the family's normalised descriptor to the ER closure's raw layout, decoded with the
passivity-certified decode (coflo.materials.closure), so every compiled response is passive and reciprocal. It learns
the scattering response: the loss is the WL82 per-incidence directional metric of the decoded closure against the
family's physical reference at importance-sampled outgoing directions; it never regresses onto physical parameters.
Recipe as WL83 (MLP width 256 x 3, head weight scale 0.1, head bias = generic initial closure, Adam, cosine
1e-3 -> 1e-5, warm-up 1,000, clip 1.0, 128 descriptors x 16 incidences per step, validation selection).

Reference data are evaluated by Mitsuba (reference-side): per descriptor, incident directions cos-uniform in
[cos 88 deg, 1], and for each, n_wo outgoing directions, half drawn by the reference BSDF's sampling and half
cosine-distributed, weighted by 1 / (n_wo q) with the mixture density q (balance heuristic).
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import closure as CL

COS_MIN = math.cos(math.radians(88.0))


# ---------------------------------------------------------------------------------------------------- reference data
def reference_set(family, descriptors, n_wi, n_wo, seed, device="cuda"):
    """Physical reference of each descriptor: dict(m [L], wi / wo [L, 3], f [L, 3] (f cos), w [L]) with lanes ordered
    (descriptor, incidence, outgoing sample); L = n * n_wi * n_wo."""
    import drjit as dr
    import mitsuba as mi
    from ..physical.interop import to_dr3, to_torch3, to_torch_rgb

    d = np.asarray(descriptors, np.float64)
    bsdf = mi.load_dict(family.bsdf_dict(d[0]))
    params = mi.traverse(bsdf)
    ctx = mi.BSDFContext()
    g = torch.Generator(device=device).manual_seed(int(seed))
    lanes = n_wi * n_wo
    half = n_wo // 2
    out = {k: [] for k in ("wi", "wo", "f", "w")}
    for i in range(len(d)):
        for k, v in family.parameters(d[i]).items():
            params[k] = v
        params.update()
        mu = torch.rand(n_wi, generator=g, device=device, dtype=torch.float64) * (1 - COS_MIN) + COS_MIN
        ph = torch.rand(n_wi, generator=g, device=device, dtype=torch.float64) * 2 * math.pi
        st = torch.sqrt(1 - mu * mu)
        wi = torch.stack([st * torch.cos(ph), st * torch.sin(ph), mu], 1).repeat_interleave(n_wo, 0)
        u = torch.rand(lanes, 3, generator=g, device=device, dtype=torch.float64)
        by_bsdf = (torch.arange(lanes, device=device) % n_wo) < half
        si = dr.zeros(mi.SurfaceInteraction3f, lanes)
        si.wi = to_dr3(wi)
        si.sh_frame = mi.Frame3f(mi.Vector3f(0, 0, 1))
        si.n = mi.Normal3f(0, 0, 1)
        bs, _ = bsdf.sample(ctx, si, mi.Float(u[:, 0].float()), mi.Point2f(mi.Float(u[:, 1].float()), mi.Float(u[:, 2].float())))
        wo_b = to_torch3(bs.wo)
        r, a = torch.sqrt(u[:, 1]), 2 * math.pi * u[:, 2]
        wo_c = torch.stack([r * torch.cos(a), r * torch.sin(a), torch.sqrt((1 - u[:, 1]).clamp_min(0))], 1)
        wo = torch.where(by_bsdf[:, None], wo_b, wo_c)
        ok = wo[:, 2] > CL.EPS
        wo = torch.where(ok[:, None], wo, torch.tensor([0., 0., 1.], dtype=wo.dtype, device=device))
        f = to_torch_rgb(bsdf.eval(ctx, si, to_dr3(wo)))
        pdf_b = bsdf.pdf(ctx, si, to_dr3(wo)).torch().to(torch.float64)
        q = .5 * pdf_b + .5 * wo[:, 2].clamp_min(0) / math.pi
        w = torch.where(ok & (q > 0), 1.0 / (n_wo * q.clamp_min(1e-30)), torch.zeros_like(q))
        f = torch.where(ok[:, None] & torch.isfinite(f), f, torch.zeros_like(f))
        for k, v in (("wi", wi), ("wo", wo), ("f", f), ("w", w)):
            out[k].append(v.to(torch.float32))
    T = {k: torch.cat(v) for k, v in out.items()}
    T["m"] = torch.arange(len(d), device=device).repeat_interleave(lanes)
    T.update(n=len(d), n_wi=n_wi, n_wo=n_wo)
    return T


def select(T, materials, groups=None, generator=None):
    """Lanes of the given descriptors (all incidences, or `groups` random incidences per descriptor)."""
    n_wi, n_wo = T["n_wi"], T["n_wo"]
    dev = T["wi"].device
    if groups is None:
        inc = torch.arange(n_wi, device=dev)[None].expand(len(materials), n_wi)
    else:
        inc = torch.stack([torch.randperm(n_wi, generator=generator, device=dev)[:groups] for _ in range(len(materials))])
    base = (materials[:, None] * n_wi + inc).reshape(-1)
    lanes = (base[:, None] * n_wo + torch.arange(n_wo, device=dev)[None]).reshape(-1)
    return {k: T[k][lanes] for k in ("wi", "wo", "f", "w")}, materials.repeat_interleave(inc.shape[1] * n_wo)


# ---------------------------------------------------------------------------------------------------- compiler
class Compiler(nn.Module):
    def __init__(self, family, width=256, depth=3):
        super().__init__()
        self.family_name, self.arm = family.name, family.arm
        self.config = dict(dim=family.dim, width=width, depth=depth)
        layers, d = [], family.dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, CL.N_RAW)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.copy_(CL.init_raw())

    def forward(self, x):
        return self.head(self.body(x))

    def closures(self, family, descriptors):
        """Decoded closure parameters for descriptors [n, dim]."""
        dev = self.head.weight.device
        x = torch.as_tensor(family.normalise(descriptors), dtype=torch.float32, device=dev)
        return CL.decode(self.arm, self(x))

    def states(self, family, descriptors):
        """Compiled states [n, 69] for the ER runtime."""
        with torch.no_grad():
            return CL.compiled_state(self.closures(family, descriptors))


def objective(arm, p, lanes, owner, n_wo):
    pred = CL.evaluate(arm, CL.gather(p, owner), lanes["wi"], lanes["wo"])
    return CL.group_terms(pred, lanes["f"], lanes["w"], n_wo)


def evaluate(compiler, family, descriptors, T, chunk=64):
    """Per-descriptor mean metric, e1, e2 over all incidences of T (T built for these descriptors, in order)."""
    rows = []
    with torch.no_grad():
        p_all = compiler.closures(family, descriptors)
        for c0 in range(0, T["n"], chunk):
            mats = torch.arange(c0, min(c0 + chunk, T["n"]), device=T["wi"].device)
            lanes, owner = select(T, mats)
            g = objective(compiler.arm, p_all, lanes, owner, T["n_wo"])
            rows.append(torch.stack([g[k].view(len(mats), T["n_wi"]).mean(1) for k in ("metric", "e1", "e2")], 1))
    r = torch.cat(rows).cpu().numpy()
    return dict(metric=r[:, 0], e1=r[:, 1], e2=r[:, 2])


def train(compiler, family, descriptors, T, *, steps, seed, val=None, batch=128, groups=16, lr=1e-3, lr_end=1e-5,
          warmup=1000, clip=1.0, val_every=2000, log=None):
    """WL83 recipe. val = (descriptors, T) for checkpoint selection (lowest mean validation metric). Returns history and
    the selected state dict (the compiler is left at the selected state)."""
    import copy
    torch.manual_seed(int(seed))
    gen = torch.Generator(device=T["wi"].device).manual_seed(int(seed))
    dev = compiler.head.weight.device
    x_all = torch.as_tensor(family.normalise(descriptors), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(compiler.parameters(), lr=lr)

    def rate(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        t = (step - warmup) / max(1, steps - warmup)
        return lr_end + .5 * (lr - lr_end) * (1 + math.cos(math.pi * t))

    history, best, t0 = [], (float("inf"), 0, copy.deepcopy(compiler.state_dict())), time.time()
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = rate(step)
        mats = torch.randperm(T["n"], generator=gen, device=dev)[:batch]
        lanes, owner = select(T, mats, groups, gen)
        p = CL.decode(compiler.arm, compiler(x_all[mats]))
        local = torch.arange(len(mats), device=dev).repeat_interleave(groups * T["n_wo"])
        loss = objective(compiler.arm, p, lanes, local, T["n_wo"])["metric"].mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(compiler.parameters(), clip)
        opt.step()
        if (step + 1) % val_every == 0 or step == steps - 1:
            entry = dict(step=step + 1, train_batch=float(loss.detach()), seconds=time.time() - t0)
            if val is not None:
                compiler.eval()
                v = float(np.mean(evaluate(compiler, family, val[0], val[1])["metric"]))
                compiler.train()
                entry["val_metric"] = v
                if v < best[0]:
                    best = (v, step + 1, copy.deepcopy(compiler.state_dict()))
            history.append(entry)
            if log is not None:
                log(entry)
    if val is not None:
        compiler.load_state_dict(best[2])
    return history, dict(selected_step=best[1], selected_val=best[0])


def oracle_fit(family, T, *, steps, seed, lr=1e-2, lr_end=1e-4, warmup=200):
    """Per-descriptor direct closure fits (no conditioning; the capacity control): raw z [n, 64] optimised on each
    descriptor's own reference lanes with the same objective. Returns the decoded closure parameters."""
    torch.manual_seed(int(seed))
    dev = T["wi"].device
    arm = family.arm
    z = nn.Parameter(CL.init_raw().to(dev)[None].repeat(T["n"], 1))
    opt = torch.optim.Adam([z], lr=lr)
    mats = torch.arange(T["n"], device=dev)
    lanes, owner = select(T, mats)
    for step in range(steps):
        t = max(0., (step - warmup) / max(1, steps - warmup))
        for pg in opt.param_groups:
            pg["lr"] = lr * (step + 1) / warmup if step < warmup else lr_end + .5 * (lr - lr_end) * (1 + math.cos(math.pi * t))
        loss = objective(arm, CL.decode(arm, z), lanes, owner, T["n_wo"])["metric"].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return CL.decode(arm, z.detach())


def save(compiler, path, meta):
    torch.save(dict(state=compiler.state_dict(), family=compiler.family_name, arm=compiler.arm, config=compiler.config,
                    meta=meta), path)


def load(path, device="cuda"):
    from .families import FAMILIES
    d = torch.load(path, map_location="cpu", weights_only=False)
    fam = FAMILIES[d["family"]]
    c = Compiler(fam, width=d["config"]["width"], depth=d["config"]["depth"])
    c.load_state_dict(d["state"])
    return c.to(device).eval(), fam, d["meta"]
