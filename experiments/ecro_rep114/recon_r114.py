"""WL114 matched reconstruction arms.

A / M: the WL111A S111A backbone (recon_r111a.FullResNet = CT-AK CompactNet with the full-resolution 3 x 3 fusion), the
unchanged 3 x 5 x 5 a-trous operator (dilations 1 / 2 / 4, 29 x 29 support, per-pixel softmax kernels: normalized and
non-negative), native LOW / HIGH reconstruction, TOTAL = LOW' + HIGH'. Stem input = WL111's 20 features + 4 descriptor slots:
  A  image-space control: slots = 0 (neutralized; identical stem shape, so identical initial weights and capacity)
  M  material-aware: slots = WL114 material descriptor at the sub-4 guide lattice: mean evaluated reflectance of the hit
     surface (lam_0 RGB, 3) and the sub-pixel std of its luminance (1; mixed-coverage / texture-edge indicator)
R3C: the WL105 R3 architecture (model105.Reconstructor('R3'): two half-capacity U-Nets, 15 x 15 kernels on LOW and HIGH,
     8 x 8 guides + log2(spp) / 5), trained on the current renderer with the WL105 contract (train_r114 r3).
"""
import torch
import torch.nn as nn

import common_r114  # noqa: F401  (sys.path)
import recon_r111 as RC
import recon_r111a as RA

NDESC = 4
CIN = RC.CIN + NDESC
ARMS = ("A", "M")


class AMNet(RA.FullResNet):
    def __init__(self, m=1.0):
        super().__init__(m)
        self.stem = RC.conv(CIN, RC.widths(m)[0])


def descriptors(arm, alb, alb_std):
    """alb (B,3,H,W), alb_std (B,1,H,W) -> (B,4,H,W) slots of `arm`."""
    d = torch.cat([alb, alb_std], 1)
    if arm == "A":
        return torch.zeros_like(d)
    if arm == "M":
        return d
    raise KeyError(arm)


def features(low, high, cover, normal, depth, ess, desc):
    return torch.cat([RC.features(low, high, cover, normal, depth, ess), desc], 1)


def load_am(path, device="cuda"):
    net = AMNet(1.0)
    net.load_state_dict(torch.load(path, map_location=device))
    return net.eval().to(device)


@torch.no_grad()
def run_am(net, arm, low, high, spp, g, fused=True):
    """Eager inference. low / high (3,H,W) fp32; g: sub-4 guides (cover, normal, depth, alb, alb_std). -> (LOW', HIGH')."""
    H, W = low.shape[-2:]
    ess = torch.full((1, 1, H, W), float(spp), device=low.device)
    d = descriptors(arm, g["alb"][None], g["alb_std"][None, None])
    x = features(low[None], high[None], g["cover"][None], g["normal"][None], g["depth"][None, None], ess, d)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = net(x.contiguous(memory_format=torch.channels_last))
    if fused:
        lo, hi = RC.spatial_fused(low[None].float(), high[None].float(), logits)
    else:
        lo, hi = RC.spatial_ref(low[None].float(), high[None].float(), logits.float())
    return lo[0], hi[0]


class GraphAM:
    """S-mode CUDA graph of one A / M network (inference only; same operations as run_am, equality tested)."""

    def __init__(self, net, arm, W=512):
        self.net, self.arm = net.to(memory_format=torch.channels_last), arm
        z = lambda *sh: torch.zeros(*sh, dtype=torch.float32, device="cuda")
        self.lo, self.hi = z(3, W, W), z(3, W, W)
        self.cover, self.normal, self.depth = z(9, W, W), z(3, W, W), z(W, W)
        self.alb, self.alb_std = z(3, W, W), z(W, W)
        self.par = z(1)
        self.out_lo, self.out_hi = z(3, W, W), z(3, W, W)
        self.W = W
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
        W = self.W
        ess = self.par.view(1, 1, 1, 1).expand(1, 1, W, W)
        d = descriptors(self.arm, self.alb[None], self.alb_std[None, None])
        x = features(self.lo[None], self.hi[None], self.cover[None], self.normal[None], self.depth[None, None], ess, d)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.net(x.contiguous(memory_format=torch.channels_last))
        lo, hi = RC.spatial_fused(self.lo[None], self.hi[None], logits)
        self.out_lo.copy_(lo[0])
        self.out_hi.copy_(hi[0])

    @torch.no_grad()
    def run(self, low, high, spp, g):
        self.par.fill_(float(spp))
        self.lo.copy_(low)
        self.hi.copy_(high)
        self.cover.copy_(g["cover"])
        self.normal.copy_(g["normal"])
        self.depth.copy_(g["depth"])
        self.alb.copy_(g["alb"])
        self.alb_std.copy_(g["alb_std"])
        self.g.replay()
        return self.out_lo, self.out_hi


# ------------------------------------------------------------------------------------------------ R3C
def r3_model():
    import model105 as M
    return M.Reconstructor("R3")


def load_r3(path, device="cuda"):
    m = r3_model().to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.eval()


def r3_aux(g8, spp):
    """R3 aux from 8 x 8 guides: coverage (9), mean normal (3), mean depth / 5, log2(spp) / 5 -> (1,14,H,W)."""
    H, W = g8["depth"].shape
    s = torch.full((1, H, W), float(torch.log2(torch.tensor(float(spp)))) / 5.0, device=g8["depth"].device)
    return torch.cat([g8["cover"], g8["normal"], g8["depth"][None] / 5.0, s], 0)[None].float()


@torch.no_grad()
def run_r3(model, comps, spp, g8):
    """comps (9,H,W) component means -> (LOW', HIGH') via the frozen R3 forward (parts)."""
    import model105 as M
    M.FUSED = True
    y, parts = model(comps[None].float(), r3_aux(g8, spp))
    return parts["low"][0], parts["high"][0]
