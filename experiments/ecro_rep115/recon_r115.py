"""WL115 reconstruction arms (one new mechanism: the surface-information slots of the stem input).

U       the WL114 M architecture unchanged (recon_r114.AMNet: FullResNet CT-AK, 24-channel stem, 216,214 parameters, the 3 x 5 x 5
        a-trous operator with dilations 1 / 2 / 4 and 29 x 29 support, native LOW / HIGH) with its 9 shape-coverage slots
        (stem input channels 6..14) carrying SCF-9 instead (surf_r115). Material descriptor slots (20..23) = WL114 M.
        Same parameter count, same stem shape, hence the same initial weights for the same seed as M_k.
M-fixed WL114 M (recon_r114.run_am(arm='M')): 9 scene-indexed coverage slots.
R3U     (LR3 engineering control) the WL105 R3 architecture (model105.Reconstructor('R3')) with its 9 coverage aux channels at
        the 8 x 8 lattice replaced by SCF-9 at 8 x 8 (m = 64); same parameter count as R3C.
Input feature order (unchanged from WL111 / WL114): log1p LOW (3), log1p HIGH (3), surface slots (9), normal (3), depth / 5,
log2 ESS / 11, material (4).
"""
import torch

import common_r115  # noqa: F401  (sys.path)
import recon_r111 as RC
import recon_r114 as RP

AMNet, load_am, run_am, GraphAM = RP.AMNet, RP.load_am, RP.run_am, RP.GraphAM
load_r3, run_r3, r3_model = RP.load_r3, RP.run_r3, RP.r3_model


def features_u(low, high, scf, normal, depth, ess, desc):
    """Identical packing to recon_r114.features with the 9 surface slots = SCF-9."""
    return torch.cat([RC.features(low, high, scf, normal, depth, ess), desc], 1)


def desc_m(alb, alb_std):
    return RP.descriptors("M", alb, alb_std)


@torch.no_grad()
def run_u(net, low, high, spp, g, fused=True):
    """Eager inference. g: sub-4 guides (scf, normal, depth, alb, alb_std). -> (LOW', HIGH')."""
    H, W = low.shape[-2:]
    ess = torch.full((1, 1, H, W), float(spp), device=low.device)
    d = desc_m(g["alb"][None], g["alb_std"][None, None])
    x = features_u(low[None], high[None], g["scf"][None], g["normal"][None], g["depth"][None, None], ess, d)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = net(x.contiguous(memory_format=torch.channels_last))
    if fused:
        lo, hi = RC.spatial_fused(low[None].float(), high[None].float(), logits)
    else:
        lo, hi = RC.spatial_ref(low[None].float(), high[None].float(), logits.float())
    return lo[0], hi[0]


class GraphU:
    """CUDA graph of one U network (inference only; the run_u statements; equality tested). Any H x W."""

    def __init__(self, net, H=512, W=512):
        self.net = net.to(memory_format=torch.channels_last)
        z = lambda *sh: torch.zeros(*sh, dtype=torch.float32, device="cuda")
        self.lo, self.hi = z(3, H, W), z(3, H, W)
        self.scf, self.normal, self.depth = z(9, H, W), z(3, H, W), z(H, W)
        self.alb, self.alb_std = z(3, H, W), z(H, W)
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
        d = desc_m(self.alb[None], self.alb_std[None, None])
        x = features_u(self.lo[None], self.hi[None], self.scf[None], self.normal[None], self.depth[None, None], ess, d)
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
        self.scf.copy_(g["scf"])
        self.normal.copy_(g["normal"])
        self.depth.copy_(g["depth"])
        self.alb.copy_(g["alb"])
        self.alb_std.copy_(g["alb_std"])
        self.g.replay()
        return self.out_lo, self.out_hi


# ------------------------------------------------------------------------------------------------ R3U (LR3 engineering control)
def r3u_aux(g8, spp):
    """R3 aux with the coverage slots = SCF-9 at 8 x 8: scf (9), mean normal (3), mean depth / 5, log2(spp) / 5."""
    H, W = g8["depth"].shape
    s = torch.full((1, H, W), float(torch.log2(torch.tensor(float(spp)))) / 5.0, device=g8["depth"].device)
    return torch.cat([g8["scf"], g8["normal"], g8["depth"][None] / 5.0, s], 0)[None].float()


@torch.no_grad()
def run_r3u(model, comps, spp, g8):
    import model105 as M
    M.FUSED = True
    y, parts = model(comps[None].float(), r3u_aux(g8, spp))
    return parts["low"][0], parts["high"][0]
