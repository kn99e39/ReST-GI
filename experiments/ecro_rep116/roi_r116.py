"""WL116 evaluation-only ROIs (reference-defined; never a reconstruction input).

transport_boundary (TB): pixels p that have at least one tap q of the actual CT-AK support (dilations 1 / 2 / 4, 5 x 5 taps,
reflect map) which the existing U guides call compatible (S0: SCF pair affinity >= 0.95, |Delta log rho| < 0.05, normal dot
>= 0.98, relative depth change < 0.03; the Stage B definition) while the reference E2 + HIGH (luminance) differs by more than
TB_TAU in log: the population where the hypothesis says transport correspondence can change a filtering decision correctly.
TB_high / TB_low: the same with the HIGH / LOW reference instead of E2 + HIGH (descriptive).
"""
import torch
import torch.nn.functional as Fn

TB_TAU = 0.1
DIL = (1, 2, 4)


def lum(x, luma):
    w = torch.as_tensor(luma, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x * w).sum(0)


def shift(x, dy, dx, r=8):
    sh = x.shape
    y = Fn.pad(x.reshape(-1, 1, *sh[-2:]).float(), (r, r, r, r), mode="reflect")
    H, W = sh[-2:]
    return y[:, :, r + dy:r + dy + H, r + dx:r + dx + W].reshape(sh)


def guide_planes(keys, rho_rgb_m, okw, normal, depth, luma):
    """keys (m,H,W) int (-1 miss), rho_rgb_m (m,3,H,W) per-sub-sample reflectance, okw (m,H,W) hit weights, normal (3,H,W),
    depth (H,W) -> dict of per-pixel planes used by S0."""
    ukeys = [int(k) for k in torch.unique(keys) if int(k) >= 0]
    cov = torch.stack([(keys == k).float().mean(0) for k in ukeys]) if ukeys else torch.zeros((1,) + keys.shape[1:], device=keys.device)
    rl = (rho_rgb_m * torch.as_tensor(luma, dtype=rho_rgb_m.dtype, device=rho_rgb_m.device).view(1, 3, 1, 1)).sum(1)
    n = okw.sum(0).clamp(min=1)
    pos = rl[okw > 0]
    eps = 1e-3 * float(pos[pos > 0].median()) if (pos > 0).any() else 1e-6
    lrho = (torch.log(rl + eps) * okw).sum(0) / n
    return {"cov": cov, "lrho": lrho, "nrm": normal, "dep": depth, "vfr": okw.mean(0)}


def tb_masks(T_e2h, T_high, T_low, gp, luma):
    """Reference (3,H,W) components + guide planes -> {'transport_boundary', 'tb_high', 'tb_low'} bool (H,W)."""
    def logl(T):
        L = lum(T, luma).clamp(min=0)
        return torch.log(L + 1e-2 * float(L[L > 0].mean()) if bool((L > 0).any()) else L + 1e-6)
    lts = {"transport_boundary": logl(T_e2h), "tb_high": logl(T_high), "tb_low": logl(T_low)}
    out = {k: torch.zeros(T_e2h.shape[-2:], dtype=torch.bool, device=T_e2h.device) for k in lts}
    cov, lrho, nrm, dep, vfr = gp["cov"], gp["lrho"], gp["nrm"], gp["dep"], gp["vfr"]
    for d in DIL:
        for i in range(-2, 3):
            for j in range(-2, 3):
                if not (i or j):
                    continue
                dy, dx = i * d, j * d
                both = (vfr > 0) & (shift(vfr, dy, dx) > 0)
                s0 = both & ((cov * shift(cov, dy, dx)).sum(0) >= 0.95) & ((lrho - shift(lrho, dy, dx)).abs() < 0.05) \
                    & ((nrm * shift(nrm, dy, dx)).sum(0) >= 0.98) & ((dep - shift(dep, dy, dx)).abs() / dep.clamp(min=1e-3) < 0.03)
                for k, lt in lts.items():
                    out[k] |= s0 & ((lt - shift(lt, dy, dx)).abs() > TB_TAU)
    return out
