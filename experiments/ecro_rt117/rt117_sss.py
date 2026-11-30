"""WL117 scene86 runtime (WL101 workloads, scaling): B2 = WL101 rt101.RT unchanged (Mitsuba >= 3.7 stack, dr.freeze, GPU state, DLPack);
B3 = rt101.RT with the generator / application executed by gen117 (exact re-organisation) and, by default, one CUDA graph that maps
(current patch geometry, relation state, source) -> table. Nothing in rt101 / model86 is edited; RT117 overrides respond() only.

Environment: DYN101_MI_DIR / DYN101_MI_VERSION as for rt101 (LabServer69: ~/rest_dyn101/external/mi_3.8.0, 3.8.0).
"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_dyn101'))
sys.path.insert(0, str(HERE))
import rt101 as R  # noqa: E402   (selects the Mitsuba build, installs the WL101 shims)
import gen117 as G  # noqa: E402
torch = R.torch
M = R.M


class RT117(R.RT):
    """rt101.RT with respond() through gen117 (graph=True: fixed-shape CUDA-graph replay; inputs copied into static buffers)."""

    def __init__(self, geom, case, model, light, graph=True, gen_opts=None):
        self._gen = G.Gen117(model, 'coarse', **(gen_opts or {}))
        self._graph = graph
        self._prog = None
        super().__init__(geom, case, model, light)

    def _build_graph(self, s):
        gen, N = self._gen, self.N

        def full(cen, nrm, tan, area, mat, hit, dbin, s):
            g2 = M.GeoState.__new__(M.GeoState)
            g2.N, g2.cen, g2.nrm, g2.tan, g2.area, g2.mat, g2.hit, g2.dbin = N, cen, nrm, tan, area, mat, hit, dbin
            c = gen.prepare(g2)
            f = gen.factors(g2, c)
            return (gen.apply(f, g2, s, c)[0].contiguous(),)
        gs = self.gs
        self._prog = G.GraphProgram(full, {'cen': gs.cen, 'nrm': gs.nrm, 'tan': gs.tan, 'area': gs.area, 'mat': gs.mat,
                                           'hit': self.hit.long().view(N, R.K), 'dbin': self.dbin.long().view(N, R.K), 's': s})

    @torch.no_grad()
    def respond(self, s, use_single=True, use_global=True):
        assert use_single and use_global
        if not self._graph:
            self.gs.hit = self.hit.long().view(self.N, R.K)
            self.gs.dbin = self.dbin.long().view(self.N, R.K)
            f = self._gen.factors(self.gs)
            return self._gen.apply(f, self.gs, s)[0].contiguous(), f
        if self._prog is None:
            self._build_graph(s)
        gs = self.gs
        B = self._prog(cen=gs.cen, nrm=gs.nrm, tan=gs.tan, area=gs.area, mat=gs.mat,
                       hit=self.hit.view(self.N, R.K), dbin=self.dbin.view(self.N, R.K), s=s)[0]   # int32 -> int64 by copy_
        return B, None

    @torch.no_grad()
    def respond_reference(self, s):
        """Untimed check: the original model86 code on the same resident state."""
        self.gs.hit = self.hit.long().view(self.N, R.K)
        self.gs.dbin = self.dbin.long().view(self.N, R.K)
        f = self.model.factors(self.gs)
        return self.model.apply(f, self.gs, s)[0].contiguous()
