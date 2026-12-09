"""WL123A (ECRO output information preservation) Stage A tracer: output-side resolution controls of the ECRO chain with an EXACT source
and exact local transport. It subclasses the unchanged WL123 Stage B tracer (tracer123b.Ctx; which subclasses tracer123 / tracer_b /
tracer_d01) and generalises only the object's outgoing table that the room reads (the "sender"):

  * the sender re-draw at the first entry of a class-1 probe walk into the object (tracer123b.Ctx._walk_sb, out 'snd') uses the sender
    spec self.SND = (mode, level, m) instead of WL123's fixed ('SA', 1, 1):
      'SA'  uniform point in the object cell of `level` x direction uniform (solid angle) in the m = k x k sub-bin of the outgoing direction
            (the table at (level, m));
      'S'   uniform point in the cell, the exact outgoing direction (spatial averaging only);
      'A'   the exact point, direction uniform in the sub-bin (angular averaging only);
    with the WL119B validity rule and up to TRIES_SND draws (tracer123b), the exact walk continuing from the re-drawn ray;
  * probe_reads_a(): one call per variant (name, cls, read, snd):
      class 2 (camera event-2 vertex on the object): read = (mode, level, m) with mode pt / S / A / SA (tracer_b.Ctx._probe_start_obj: the
               object's outgoing table read at the camera's read); snd unused (the read IS the object's table);
      class 1 (camera event-2 vertex on a stationary rectangle): read = ('pt1', 1, 1) exact point or ('S1', L, 1) uniform point in the
               L x L sub-cell of the read's 25 cm room patch (L = 1 the ECRO patch); snd None (exact transport at the object) or a
               sender spec (mode, level, m) applied at the walk's first entry into the object.
    The candidate / walk / re-draw random streams are those of tracer123b.probe_reads_b (common random numbers across variants), so
    ('S1', 1, 1) + ('SA', 1, 1) reproduces WL123's c1_es_X and ('S1', 1, 1) + None its c1_ec_X.
Nothing of WL119A / WL119B / WL123 is modified."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import tracer123b as TBB  # noqa: E402

TB, C, mi, dr = TBB.TB, TBB.C, TBB.mi, TBB.dr
F, U, I32, B_ = TBB.F, TBB.U, TBB.I32, TBB.B_
TRIES_SND = TBB.TRIES_SND


class Ctx(TBB.Ctx):
    SND = ('SA', 1, 1)

    def _redraw_entry(self, si, d, active, rs):
        """tracer123b.Ctx._redraw_entry with the sender spec self.SND = (mode, level, m) (identical random-number consumption)."""
        mode, lev, m = self.SND
        surf = self.lens_face(si) if self.obj_lens else U(0)
        got = B_(False); ps_s = mi.Point3f(0.0); wd_s = mi.Vector3f(0.0, 0.0, 1.0)
        for _ in range(TRIES_SND):
            uu = [rs.next_1d() for _ in range(4)]
            need = active & ~got
            ps, nn, wd = self._probe_start_obj(si.p, -d, surf, lev, m, mode, uu)
            ok = need & (dr.dot(wd, nn) > 1e-3)
            sh = self.scene.ray_intersect(mi.Ray3f(ps + wd * 2e-3, -wd), ok)
            ok &= self.on_object(sh) & (dr.norm(sh.p - ps) < 1e-3)
            ps_s = dr.select(ok, ps, ps_s); wd_s = dr.select(ok, wd, wd_s); got |= ok
            rs.schedule_state(); dr.schedule(ps_s, wd_s, got); dr.eval()
            if not dr.any(active & ~got):
                break
        return mi.Ray3f(ps_s + wd_s * 2e-3, -wd_s), got

    def probe_reads_a(self, reads, variants, seed, K=1, chunk_reads=1 << 17):
        """variants: list of (name, cls, read, snd); see the module docstring. Returns {name: probe_reads_b output}."""
        out = {}
        for name, cls, read, snd in variants:
            mode, lev, m = read
            if cls == 2:
                assert mode in ('pt', 'S', 'A', 'SA') and snd is None
                v = (name, lev, m, mode, 2, None, None)
            else:
                assert mode in ('pt1', 'S1')
                self.SND = tuple(snd) if snd is not None else ('SA', 1, 1)
                v = (name, lev, m, mode, 1, None, 'snd' if snd is not None else None)
            out.update(self.probe_reads_b(reads, [v], seed, {}, K=K, chunk_reads=chunk_reads))
        self.SND = ('SA', 1, 1)
        return out
