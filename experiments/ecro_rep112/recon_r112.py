"""WL112 matched reconstruction arms on the S111A backbone (recon_r111a.FullResNet: CT-AK CompactNet with the WL111A
full-resolution 3 x 3 fusion), the unchanged 3 x 5 x 5 à-trous operator and fused filtering.

Common input interface (all arms): WL111's 20 feature channels + 8 descriptor slots = 28 stem inputs:
  slots 0-1  G1: log1p(sample std of the LOW / HIGH sample luminance)        (generic transport information)
  slots 2-4  R1: log1p(primary-vertex readout of B, the learned events-2..5 outgoing radiance)   (ECRO-native)
  slots 5-7  Rq: log1p(primary-vertex readout of Bq, the learned once-scattered outgoing radiance) (ECRO-native)
Arms (identical network, parameters, initialisation, data stream; only which slots carry information):
  A   image-space control                    slots 0-7 = 0
  B   generic transport control              G1
  C1  ECRO-aware, indirect readout only      G1 + R1
  C2  ECRO-aware, decomposition-aligned      G1 + R1 + Rq   (Rq aligned with LOW's direct E1, R1 with E2 + HIGH)
  D   information-destroying budget control  G1 + R1p + Rqp: the same lookups through patch-permuted tables (same
      channels, patch structure and per-shape value sets; wrong patch-to-value correspondence)
"""
import torch
import torch.nn as nn

import common_r112  # noqa: F401
import recon_r111 as RC
import recon_r111a as RA

NDESC = 8
CIN = RC.CIN + NDESC
ARMS = ("A", "B", "C1", "C2", "D")


class RepNet(RA.FullResNet):
    def __init__(self, m=1.0):
        super().__init__(m)
        c0 = RC.widths(m)[0]
        self.stem = RC.conv(CIN, c0)


def descriptors(arm, g1, r1, rq, r1p, rqp):
    """g1 (B,2,H,W) sample std (0 where unavailable); r1, rq, r1p, rqp (B,3,H,W) readouts -> (B,8,H,W) slots for `arm`."""
    z2, z3 = torch.zeros_like(g1), torch.zeros_like(r1)
    G = torch.log1p(g1.clamp(min=0))
    lg = lambda x: torch.log1p(x.clamp(min=0))
    if arm == "A":
        return torch.cat([z2, z3, z3], 1)
    if arm == "B":
        return torch.cat([G, z3, z3], 1)
    if arm == "C1":
        return torch.cat([G, lg(r1), z3], 1)
    if arm == "C2":
        return torch.cat([G, lg(r1), lg(rq)], 1)
    if arm == "D":
        return torch.cat([G, lg(r1p), lg(rqp)], 1)
    raise KeyError(arm)


def features(low, high, cover, normal, depth, ess, desc):
    return torch.cat([RC.features(low, high, cover, normal, depth, ess), desc], 1)


class Candidate(RC.Candidate):
    """RC.Candidate.spatial with the descriptor slots appended to the features (eager / fused path)."""

    def __init__(self, net, arm, device="cuda", fused=True):
        super().__init__(net, None, device, fused)
        self.arm = arm

    @torch.no_grad()
    def spatial_desc(self, low, high, ess, g, g1, rd):
        """rd: dict r1, rq, r1p, rqp (3,H,W)."""
        H, W = low.shape[-2:]
        d = descriptors(self.arm, g1[None], rd["r1"][None], rd["rq"][None], rd["r1p"][None], rd["rqp"][None])
        x = features(low[None], high[None], g["cover"][None], g["normal"][None], g["depth"][None, None], ess.view(1, 1, H, W), d)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.net(x.to(memory_format=torch.channels_last))
        if self.fused:
            lo, hi = RC.spatial_fused(low[None].float(), high[None].float(), logits)
        else:
            lo, hi = RC.spatial_ref(low[None].float(), high[None].float(), logits.float())
        return lo[0], hi[0]


def load(path, arm, device="cuda"):
    net = RepNet(1.0)
    net.load_state_dict(torch.load(path, map_location=device))
    return Candidate(net, arm, device)


class GraphRep:
    """S-mode CUDA graph of one matched arm (inference only, same kernels as Candidate.spatial_desc; equality tested):
    static input buffers for LOW / HIGH, guides, the frame tap's second moments (m2) and the readouts; the descriptor
    encoding (sample std from m2 and the current means, log1p of the readouts) runs inside the graph."""

    def __init__(self, cand, n):
        self.cand, self.n = cand, n
        dev = cand.dev
        self.Wd = W = int(round(n ** 0.5))
        z = lambda *sh: torch.zeros(*sh, dtype=torch.float32, device=dev)
        self.lo_in, self.hi_in = z(3, W, W), z(3, W, W)
        self.cover, self.normal, self.depth = z(9, W, W), z(3, W, W), z(W, W)
        self.m2, self.r1, self.rq = z(2, W, W), z(3, W, W), z(3, W, W)
        self.par = z(2)                  # spp, spp / (spp - 1) (0 at 1 spp)
        self.out = z(3, W, W)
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
        W = self.Wd
        L, Hh = self.lo_in[None], self.hi_in[None]
        lum = lambda a: 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]
        ml, mh = lum(self.lo_in), lum(self.hi_in)
        g1 = (torch.stack([self.m2[0] - ml * ml, self.m2[1] - mh * mh]).clamp(min=0) * self.par[1]).sqrt()
        d = descriptors(self.cand.arm, g1[None], self.r1[None], self.rq[None], self.r1[None], self.rq[None])
        ess = self.par[0].expand(1, 1, W, W)
        x = features(L, Hh, self.cover[None], self.normal[None], self.depth[None, None], ess, d)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.cand.net(x.to(memory_format=torch.channels_last))
        lo, hi = RC.spatial_fused(L, Hh, logits)
        self.out.copy_((lo + hi)[0])

    @torch.no_grad()
    def run(self, low, high, spp, g, m2, r1, rq):
        """Current means, guides, frame-tap m2, readouts (r1 / rq may be None for arms that do not read them; the D arm is
        not timed: its cost equals C2's). -> TOTAL (3,H,W) (view of the static output buffer)."""
        self.par.copy_(torch.tensor([float(spp), spp / (spp - 1) if spp > 1 else 0.0]))
        self.lo_in.copy_(low)
        self.hi_in.copy_(high)
        self.cover.copy_(g["cover"])
        self.normal.copy_(g["normal"])
        self.depth.copy_(g["depth"])
        if m2 is not None:
            self.m2.copy_(m2)
        if r1 is not None:
            self.r1.copy_(r1)
        if rq is not None:
            self.rq.copy_(rq)
        self.g.replay()
        return self.out
