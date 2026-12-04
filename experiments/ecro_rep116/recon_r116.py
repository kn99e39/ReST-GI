"""WL116 reconstruction arms: WL115 U + one transport-correspondence mechanism, TCK (transport-compatibility kernel
modulation).

U    WL115 U unchanged (recon_r115; 24-channel stem, 216,214 parameters, the 3 x 5 x 5 a-trous operator with dilations 1 / 2 /
     4, native LOW / HIGH).
TCK  U + a per-pixel descriptor field X (from a scene adapter; never a reference) used in two ways:
     (1) features: 4 extra stem input channels, log1p of the pixel's mean descriptor RGB (3) and the within-pixel std of its
         log luminance (1), through a separate zero-initialized 3 x 3 convolution added to the stem's output (identical to a
         28-channel stem whose 4 extra input weights start at 0);
     (2) kernel modulation: for every pass p (dilation d_p), component c (LOW / HIGH) and tap t with q = reflect(p + d_p o_t),
             logits'[p, c, t] = logits[p, c, t] + beta[p, c] * logA_X(p, q),
             logA_X(p, q) = max(-(mu_p - mu_q)^2 / (2 (S0^2 + s_p^2 + s_q^2)), LOGA_MIN)   (0 if p or q has no valid sample)
         where mu / s are the mean / std of log(lum X + eps) over the pixel's valid sub-samples (a Gaussian overlap of the two
         pixels' descriptor distributions), and beta = softplus(head_b(f)) >= 0 comes from a zero-weight 1 x 1 head on the fused
         features (bias BETA_BIAS: beta ~ 1.2e-4 at initialization). The softmax of the a-trous operator is unchanged, so every
         kernel stays normalized and non-negative, a constant field is preserved, and LOW / HIGH / TOTAL composition is unchanged;
         beta = 0 gives U exactly.
Arms. A TNet carries one relation per descriptor in its list (features 4 per relation, beta 6 per relation; the logit terms add):
  first candidate (Stage E, single relation; recorded, not the final mechanism):  T1 = (R1,), G1 = (edir,), D1 = (R1D,)
  refined, component-semantic (the one diagnosed refinement; final):            G = (edir,), T = (edir, R1), D = (edir, R1D)
  R1   the ECRO readout at the primary vertex toward the camera (learned events >= 2)        ECRO-native
  edir the BSDF-free direct irradiance with shadow rays (generic renderer information)      generic
  R1D  R1 through within-shape / within-object patch-deranged tables                       semantic control
Construction: AMNet is built first with the realization's seed (the U_k initial weights exactly); the extra modules are
created under a forked RNG and zero-initialized, so the global RNG and the data stream equal U_k's.
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import common_r116  # noqa: F401  (sys.path)
import recon_r111 as RC
import recon_r114 as RP
import recon_r115 as RU

NX = 4
NBETA = 6
S0 = 0.05
LOGA_MIN = -20.0
BETA_BIAS = -9.0
DIL = RC.DILATIONS
ARMS = {"T1": ("R1",), "G1": ("edir",), "D1": ("R1D",), "G": ("edir",), "T": ("edir", "R1"), "D": ("edir", "R1D")}


def descs_of(name):
    """model / arm name (e.g. 'T_r3', 'T_LR3_r0', 'G1_r0') -> its descriptor tuple."""
    return ARMS[name.split("_r")[0].replace("_LR3", "")]


class TNet(RP.AMNet):
    def __init__(self, nrel=1):
        super().__init__(1.0)
        c0 = RC.widths(1.0)[0]
        self.nrel = nrel
        with torch.random.fork_rng(devices=[]):
            self.stem_x = nn.Conv2d(NX * nrel, c0, 3, padding=1, bias=False)
            self.head_b = nn.Conv2d(2 * c0, NBETA * nrel, 1)
        nn.init.zeros_(self.stem_x.weight)
        nn.init.zeros_(self.head_b.weight)
        nn.init.constant_(self.head_b.bias, BETA_BIAS)

    def forward(self, x):
        """x: (B, 24 + NX, H, W) -> (logits (B,150,H,W), beta (B,6,H,W) >= 0)."""
        r = Fn.relu
        s0 = r(self.stem(x[:, :RP.CIN]) + self.stem_x(x[:, RP.CIN:]))
        s1 = r(self.e1(r(self.d1(s0))))
        s2 = r(self.e2(r(self.d2(s1))))
        s3 = r(self.e3(r(self.d3(s2))))
        u = Fn.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u = r(self.u2(torch.cat([u, s2], 1)))
        u = Fn.interpolate(u, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u = r(self.u1(torch.cat([u, s1], 1)))
        u = Fn.interpolate(u, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        f = r(self.fuse(torch.cat([u, s0], 1)))
        beta = Fn.softplus(self.head_b(f).float())
        return self.head(f), beta


def base_params(net):
    """the U-part parameters (AMNet's, in registration order) of a TNet."""
    return [p for n, p in net.named_parameters() if not n.startswith(("stem_x", "head_b"))]


def relation(mu, sig, valid, d):
    """mu, sig, valid (B,1,H,W) -> logA (B,25,H,W) at the taps of one dilated 5 x 5 pass (reflect map as recon_r111.atrous_ref)."""
    B, _, H, W = mu.shape
    r = 2 * d

    def taps(x):
        return Fn.unfold(Fn.pad(x, (r, r, r, r), mode="reflect"), 5, dilation=d).view(B, 25, H, W)
    mq, sq, vq = taps(mu), taps(sig), taps(valid)
    la = -(mu - mq) ** 2 / (2.0 * (S0 * S0 + sig * sig + sq * sq))
    return la.clamp(min=LOGA_MIN) * (valid * vq)


def modulate(logits, beta, mu, sig, valid):
    """logits (B,150,H,W) [pass][component][tap]; beta (B,6R,H,W) [relation][pass][component]; mu / sig / valid (B,R,H,W)
    -> modulated logits (fp32): logits + sum over relations r of beta_r * logA_r."""
    B, _, H, W = logits.shape
    v = logits.float().contiguous().view(B, len(DIL), RC.NCOMP, 25, H, W)
    out = []
    for p, d in enumerate(DIL):
        acc = v[:, p]
        for r in range(mu.shape[1]):
            la = relation(mu[:, r:r + 1], sig[:, r:r + 1], valid[:, r:r + 1], d)
            b = beta[:, NBETA * r + RC.NCOMP * p:NBETA * r + RC.NCOMP * (p + 1)]
            acc = acc + b[:, :, None] * la[:, None]
        out.append(acc)
    return torch.stack(out, 1).view(B, len(DIL) * RC.NCOMP * 25, H, W)


def stack_fields(fields):
    """list of descriptor fields (recon_r116.field) -> one dict: feat (4R,H,W), mu / sig / valid (R,H,W)."""
    return {"feat": torch.cat([f["feat"] for f in fields], 0), "mu": torch.stack([f["mu"] for f in fields]),
            "sig": torch.stack([f["sig"] for f in fields]), "valid": torch.stack([f["valid"] for f in fields])}


def features_t(low, high, scf, normal, depth, ess, desc, xfeat):
    return torch.cat([RU.features_u(low, high, scf, normal, depth, ess, desc), xfeat], 1)


def load_t(path, device="cuda"):
    sd = torch.load(path, map_location=device)
    net = TNet(sd["head_b.bias"].numel() // NBETA)
    net.load_state_dict(sd)
    return net.eval().to(device)


@torch.no_grad()
def run_t(net, low, high, spp, g, xd, fused=True, return_beta=False):
    """Eager inference. g: WL115 sub-4 guides; xd: stacked descriptor fields (stack_fields: feat (4R,H,W), mu / sig / valid (R,H,W))
    -> (LOW', HIGH')."""
    H, W = low.shape[-2:]
    ess = torch.full((1, 1, H, W), float(spp), device=low.device)
    d = RU.desc_m(g["alb"][None], g["alb_std"][None, None])
    x = features_t(low[None], high[None], g["scf"][None], g["normal"][None], g["depth"][None, None], ess, d, xd["feat"][None])
    with torch.autocast("cuda", dtype=torch.float16):
        logits, beta = net(x.contiguous(memory_format=torch.channels_last))
    lg = modulate(logits, beta.float(), xd["mu"][None].float(), xd["sig"][None].float(), xd["valid"][None].float())
    if fused:
        lo, hi = RC.spatial_fused(low[None].float(), high[None].float(), lg)
    else:
        lo, hi = RC.spatial_ref(low[None].float(), high[None].float(), lg)
    if return_beta:
        return lo[0], hi[0], beta[0], lg[0]
    return lo[0], hi[0]


# ------------------------------------------------------------------------------------------------ descriptor field
EPS_REL = 1e-3


def field(z_rgb, w, luma):
    """Per-sub-sample descriptor RGB z_rgb (m,3,H,W) >= 0 and validity w (m,H,W) -> the TCK descriptor field.
    eps = EPS_REL x the frame's mean descriptor luminance over valid sub-samples (a runtime statistic, no reference)."""
    lumw = torch.as_tensor(luma, dtype=z_rgb.dtype, device=z_rgb.device).view(1, 3, 1, 1)
    z = (z_rgb * lumw).sum(1)
    n = w.sum(0)
    tot = float((z * w).sum())
    cnt = float(w.sum())
    eps = EPS_REL * (tot / cnt if cnt > 0 else 1.0) + 1e-12
    lz = torch.log(z.clamp(min=0) + eps)
    nn_ = n.clamp(min=1)
    mu = (lz * w).sum(0) / nn_
    sig = ((((lz - mu) ** 2) * w).sum(0) / nn_).clamp(min=0).sqrt()
    mrgb = (z_rgb * w[:, None]).sum(0) / nn_
    feat = torch.cat([torch.log1p(mrgb.clamp(min=0)), sig[None]], 0)
    return {"feat": feat, "mu": mu, "sig": sig, "valid": (n > 0).float()}


class GraphT:
    """CUDA graph of one TNet (inference only; run_t statements with the fused operator; equality tested). Any H x W."""

    def __init__(self, net, H=512, W=512):
        self.net = net.to(memory_format=torch.channels_last)
        z = lambda *sh: torch.zeros(*sh, dtype=torch.float32, device="cuda")
        self.lo, self.hi = z(3, H, W), z(3, H, W)
        self.scf, self.normal, self.depth = z(9, H, W), z(3, H, W), z(H, W)
        self.alb, self.alb_std = z(3, H, W), z(H, W)
        R = net.nrel
        self.xf, self.mu, self.sig, self.val = z(NX * R, H, W), z(R, H, W), z(R, H, W), z(R, H, W)
        self.par = z(1)
        self.out_lo, self.out_hi = z(3, H, W), z(3, H, W)
        self.H, self.W = H, W
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad():
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._body()
            torch.cuda.current_stream().wait_stream(s)
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                self._body()
        torch.cuda.synchronize()

    def _body(self):
        H, W = self.H, self.W
        ess = self.par.view(1, 1, 1, 1).expand(1, 1, H, W)
        d = RU.desc_m(self.alb[None], self.alb_std[None, None])
        x = features_t(self.lo[None], self.hi[None], self.scf[None], self.normal[None], self.depth[None, None], ess, d, self.xf[None])
        with torch.autocast("cuda", dtype=torch.float16):
            logits, beta = self.net(x.contiguous(memory_format=torch.channels_last))
        lg = modulate(logits, beta.float(), self.mu[None], self.sig[None], self.val[None])
        lo, hi = RC.spatial_fused(self.lo[None], self.hi[None], lg)
        self.out_lo.copy_(lo[0])
        self.out_hi.copy_(hi[0])

    @torch.no_grad()
    def run(self, low, high, spp, g, xd):
        self.par.fill_(float(spp))
        self.lo.copy_(low)
        self.hi.copy_(high)
        for k in ("scf", "normal", "depth", "alb", "alb_std"):
            getattr(self, k).copy_(g[k])
        self.xf.copy_(xd["feat"])
        self.mu.copy_(xd["mu"])
        self.sig.copy_(xd["sig"])
        self.val.copy_(xd["valid"])
        self.g.replay()
        return self.out_lo, self.out_hi
