"""WL116 learned candidate ECRO-CARM: WL115 ECRO-CAR (model115.ECROCAR, unchanged and constructed FIRST, so a fixed seed gives the
identical initialisation of every ECROL4 shared parameter, child_emb and head_r as CAR1 / CAR2) + one modulation head constructed LAST.

Modulation head input per (active cell, child, bin): exactly head_r's input (patch token + bin embedding, sub-cell embedding, child
embedding, parent VHS descriptors, child geometric descriptors; geometry only: no radiance, camera, light or reference input).
Output g = softplus(.) [A, 16, NB, 3, J] >= 0, normalised per (child, bin, colour) so that the within-bin mean of the modulation is 1
(g~_j = g_j / sum_i g_i E[h_i]); M(fz, fp) = sum_j g~_j h_j(fz, fp) on the selected Stage B basis. The rendered table is the Stage B CARM
form M x [(1 - w) T4 + w T16] with the SAME learned T4 / T16 as ECRO-CAR (linear in the source through the channel activations; the
modulation is source independent). Bias initialisation softplus^-1(1): M = 1 at initialisation.
"""
import math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115')); sys.path.insert(0, str(HERE.parent / 'ecro_sss113'))
sys.path.insert(0, str(HERE.parent / 'ecro86'))
import model115 as MC  # noqa: E402
import model113 as M3  # noqa: E402
import model86 as M  # noqa: E402
import tracer116 as T6  # noqa: E402

NB = MC.NB


class ECROCARM(MC.ECROCAR):
    def __init__(self, basis):
        super().__init__()
        self.basis = basis
        self.J = T6.nbasis(basis)
        A, G, gm = T6.subbin_design(basis, 8)
        self.register_buffer('Gram', torch.as_tensor(G, dtype=torch.float32))
        self.register_buffer('gmean', torch.as_tensor(gm, dtype=torch.float32))
        d = M.A['token_dim']
        self.head_m = M.mlp(d + 16 + M3.SUB_DIM + MC.CH_DIM + MC.NPD + MC.NCD, d, 3 * self.J, 2)
        with torch.no_grad():
            self.head_m[-1].weight.mul_(0.1)
            self.head_m[-1].bias.fill_(math.log(math.e - 1.0))

    def factors(self, gs):
        """model115.ECROCAR.factors (statement-identical) + the modulation coefficients g [A, 16, NB, 3, J]."""
        N = gs.N
        Ft = self.form_factors(gs)
        opn = 1.0 - Ft.sum(1, keepdim=True)
        x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, self.mat_mlp(self.mat_states[gs.mat]), opn], 1)
        t = self.inp(x)
        for l in range(self.rounds):
            m = Ft @ self.msg[l](t)
            gm = self.glb[l](t).mean(0, keepdim=True).expand(N, -1)
            t = t + self.upd[l](torch.cat([t, m, gm], 1))
        be = torch.cat([self.bin_dirs, self.bin_emb], 1)
        tb = torch.cat([t.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
        f = {'c': Fn.softplus(self.head_c(tb)).view(N, NB, 3, self.R), 'a': Fn.softplus(self.head_a(tb)).view(N, NB, 3, self.R),
             'Q': Fn.softplus(self.head_Q(t)).view(N, 3, self.RHO, self.R), 'P': Fn.softplus(self.head_P(t)).view(N, 3, self.R, self.RHO)}
        sup = gs.sup
        Rn = sup.numel()
        if Rn:
            tbs = tb[sup]
            desc = gs.desc[sup]
            z = torch.cat([tbs.view(Rn, 1, NB, -1).expand(Rn, M3.NS, NB, tbs.shape[-1]),
                           self.sub_emb.view(1, M3.NS, 1, M3.SUB_DIM).expand(Rn, M3.NS, NB, M3.SUB_DIM),
                           desc.view(Rn, M3.NS, 1, M3.NDESC).expand(Rn, M3.NS, NB, M3.NDESC)], 3)
            f['a_sub'] = Fn.softplus(self.head_s(z)).view(Rn, M3.NS, NB, 3, self.R)
        A_ = gs.act_pid.numel() if getattr(gs, 'act_pid', None) is not None else 0
        if A_:
            ta = tb[gs.act_pid]
            z = torch.cat([ta.view(A_, 1, NB, -1).expand(A_, MC.NCH, NB, ta.shape[-1]),
                           self.sub_emb[gs.act_sub].view(A_, 1, 1, M3.SUB_DIM).expand(A_, MC.NCH, NB, M3.SUB_DIM),
                           self.child_emb.view(1, MC.NCH, 1, MC.CH_DIM).expand(A_, MC.NCH, NB, MC.CH_DIM),
                           gs.desc[gs.act_pid, gs.act_sub].view(A_, 1, 1, MC.NPD).expand(A_, MC.NCH, NB, MC.NPD),
                           gs.cdesc.view(A_, MC.NCH, 1, MC.NCD).expand(A_, MC.NCH, NB, MC.NCD)], 3)
            f['a_ch'] = Fn.softplus(self.head_r(z)).view(A_, MC.NCH, NB, 3, self.R)
            g = Fn.softplus(self.head_m(z)).view(A_, MC.NCH, NB, 3, self.J)
            f['g_ch'] = g / (g * self.gmean).sum(-1, keepdim=True).clamp(min=1e-8)          # within-bin mean of M = 1
        return f

    def moments(self, Bc, g):
        """Predicted basis moments E_U[T h_j] of the modulated child values: Bc [L,A,16,NB,3], g [A,16,NB,3,J] -> [L,A,16,NB,3,J]."""
        return Bc.unsqueeze(-1) * (g @ self.Gram).unsqueeze(0)
