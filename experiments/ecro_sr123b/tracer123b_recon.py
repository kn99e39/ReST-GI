"""Same-state reconstruction for WL123B. No changes to the inherited R1 tracer or slot measure."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_oi123a"))
import tracer123a as TA

mi, dr, C = TA.mi, TA.dr, TA.C
F, U, I32, B = TA.F, TA.U, TA.I32, TA.B_
TB, LB = TA.TB, TA.TB.LB
Rng = TA.TBB.Rng
TAU = 2 * math.pi


def axis(x, count, periodic=False):
    """Cell-centre linear hats, with constant extension at a nonperiodic boundary."""
    x = x - 0.5
    lo = dr.floor(x)
    fraction = x - lo
    if periodic:
        return U(lo + F(count)) % U(count), U(lo + F(count) + 1) % U(count), fraction
    return U(dr.clamp(lo, 0, F(count) - 1)), U(dr.clamp(lo + 1, 0, F(count) - 1)), fraction


def bilinear(x, y, nx, ny, periodic_x=False):
    x0, x1, tx = axis(x, nx, periodic_x)
    y0, y1, ty = axis(y, ny)
    return [(y0 * nx + x0, (1 - tx) * (1 - ty)), (y0 * nx + x1, tx * (1 - ty)),
            (y1 * nx + x0, (1 - tx) * ty), (y1 * nx + x1, tx * ty)]


def pick(stencil, u):
    """Categorical choice from a nonnegative stencil. Weights need not sum to one."""
    mass = sum(weight for _, weight in stencil)
    target = u * mass
    acc = F(0)
    chosen = stencil[0][0]
    for address, weight in stencil:
        chosen = dr.select((weight > 0) & (target >= acc), address, chosen)
        acc += weight
    return chosen


def gather(table, stencil):
    return sum((dr.gather(F, table, address) * weight for address, weight in stencil), F(0))


def vectors(host, dtype):
    return dtype(*(F(np.ascontiguousarray(host[:, j])) for j in range(3)))


class Ctx(TA.Ctx):
    sender = ""

    def n_slots1(self):
        return len(self._frame_table(1)) // 9 * C.NB

    def _object_chart(self, p, surf):
        if self.obj_sphere:
            q = (p - self.SC) / C.R_SPH
            ny, nx = C.SPH_NZ, C.SPH_NPHI
            y = dr.clamp((q.y + 1) * (0.5 * ny), 0, ny)
            pole = dr.clamp(1 - 2 * dr.minimum(y, ny - y), 0, 1)
            pole_row = dr.select(y < ny / 2, U(0), U(ny - 1))
            offset = U(0)
        else:
            q = p - self.LCv
            ny_cap, nx, nrim, ny_rim = LB.grid()
            assert nx == nrim
            rim = surf == 2
            top = surf == 0
            cap_c = dr.select(top, self.CTOP, self.CBOT)
            cos_t = dr.select(top, p.y - cap_c.y, cap_c.y - p.y) / LB.R_CURV
            cap_y = dr.clamp((1 - cos_t) * (ny_cap / (1 - LB.COS_TMAX)), 0, ny_cap)
            y = dr.select(rim, dr.clamp((q.y / LB.EDGE + 0.5) * ny_rim, 0, ny_rim), cap_y)
            ny = dr.select(rim, U(ny_rim), U(ny_cap))
            pole = dr.select(rim, 0.0, dr.clamp(1 - 2 * y, 0, 1))
            pole_row = U(0)
            offset = surf * (ny_cap * nx)
        x = (dr.atan2(q.z, q.x) + math.pi) * (nx / TAU)
        return x, y, nx, ny, offset, pole, pole_row

    def spatial(self, p, surf, w, enabled):
        own = self.sphere_cell(p, 1)[0] if self.obj_sphere else self.lens_cell(p, surf, 1)[0]
        if not enabled:
            return [(own, F(1))]
        x, y, nx, ny, offset, pole, pole_row = self._object_chart(p, surf)
        ordinary = [(offset + j, a * (1 - pole)) for j, a in bilinear(x, y, nx, ny, True)]
        polar = [(offset + pole_row * nx + j, pole / nx) for j in range(nx)]
        # Below the centre-frame horizon an adjacent patch has no matching outgoing support.
        # Keep the original owning lookup if all adjacent centres are out of support.
        usable = [(j, a * dr.clamp(dr.dot(w, self._cell_frame(j, 1)[2]) * C.NZ, 0, 1))
                  for j, a in ordinary + polar]
        mass = sum(a for _, a in usable)
        return [(j, a / dr.select(mass > 0, mass, 1)) for j, a in usable] + [(own, dr.select(mass <= 0, F(1), F(0)))]

    def angular(self, cell, w, enabled):
        t, b, n = self._cell_frame(cell, 1)
        x, y, z = dr.dot(w, t), dr.dot(w, b), dr.dot(w, n)
        if not enabled:
            return [(self.bin_of(x, y, z), F(1))]
        azimuth = (dr.atan2(y, x) + math.pi) * (C.NPHI / TAU)
        z_cell = dr.clamp(z, 0, 1) * C.NZ
        polar = dr.clamp(1 - 2 * (C.NZ - z_cell), 0, 1)
        ordinary = [(j, a * (1 - polar)) for j, a in bilinear(azimuth, z_cell, C.NPHI, C.NZ, True)]
        return ordinary + [((C.NZ - 1) * C.NPHI + j, polar / C.NPHI) for j in range(C.NPHI)]

    def room(self, p, pid):
        if not hasattr(self, "_room_grid"):
            indices = np.arange(self.L.NRECT)
            grid = np.empty((self.L.NRECT, 5), np.uint32)
            for r, entry in enumerate(self.L.R):
                nu, nv = entry[6:8]
                base = self.L.RBASE[r]
                local = indices[base:base + nu * nv] - base
                grid[base:base + nu * nv] = np.column_stack(
                    (local % nu, local // nu, np.full_like(local, nu),
                     np.full_like(local, nv), np.full_like(local, base)))
            self._room_grid = U(grid.ravel())
            self._room_centres = mi.Point3f(*(F(self.L.PC[:self.L.NRECT, j].astype(np.float32)) for j in range(3)))
        col, row, nx, ny, base = [dr.gather(U, self._room_grid, U(pid) * 5 + j) for j in range(5)]
        def read_vec(start, vec_type):
            return vec_type(*(dr.gather(F, self.PTB, U(pid) * TB.PTS + start + j) for j in range(3)))
        o = read_vec(0, mi.Point3f)
        e1, e2 = read_vec(3, mi.Vector3f), read_vec(6, mi.Vector3f)
        x = F(col) + dr.dot(p - o, e1) / dr.squared_norm(e1)
        y = F(row) + dr.dot(p - o, e2) / dr.squared_norm(e2)
        return [(base + j, a) for j, a in bilinear(x, y, nx, ny)]

    def sender_slot(self, p, surf, w, arm, u, v):
        cell = pick(self.spatial(p, surf, w, "S" in arm), u)
        bin_id = pick(self.angular(cell, w, "A" in arm), v)
        return cell, bin_id

    def sender_query(self, p, surf, w, arm, u, v):
        cell, bin_id = self.sender_slot(p, surf, w, arm, u, v)
        if not hasattr(self, "_centres"):
            if self.obj_sphere:
                _, _, n = self._cell_frame(dr.arange(U, C.SPH_NPHI * C.SPH_NZ), 1)
                self._centres = self.SC + C.R_SPH * n
            else:
                centres = np.array([row["c"] for row in LB.patches(self.L.LC)], np.float32)
                self._centres = vectors(centres, mi.Point3f)
        query = dr.gather(mi.Point3f, self._centres, cell)
        t, b, n = self._cell_frame(cell, 1)
        z = (F(bin_id // C.NPHI) + 0.5) / C.NZ
        phi = (F(bin_id % C.NPHI) + 0.5) * (TAU / C.NPHI) - math.pi
        r = dr.sqrt(1 - z * z)
        return query, t * (r * dr.cos(phi)) + b * (r * dr.sin(phi)) + n * z

    def _redraw_entry(self, si, d, active, rs):
        if not self.sender:
            return super()._redraw_entry(si, d, active, rs)
        surf = self.lens_face(si) if self.obj_lens else U(0)
        # Select one original slot, then hold it fixed during all validity attempts.
        point, direction = self.sender_query(si.p, surf, -d, self.sender, rs.next_1d(), rs.next_1d())
        dr.eval(point, direction)
        got = B(False)
        chosen_point, chosen_direction = mi.Point3f(0), mi.Vector3f(0, 0, 1)
        for _ in range(TA.TRIES_SND):
            u = [rs.next_1d() for _ in range(4)]
            p, n, w = self._probe_start_obj(point, direction, surf, 1, 1, "SA", u)
            valid = active & ~got & (dr.dot(w, n) > 1e-3)
            hit = self.scene.ray_intersect(mi.Ray3f(p + w * 2e-3, -w), valid)
            valid &= self.on_object(hit) & (dr.norm(hit.p - p) < 1e-3)
            chosen_point = dr.select(valid, p, chosen_point)
            chosen_direction = dr.select(valid, w, chosen_direction)
            got |= valid
            rs.schedule_state()
            dr.eval(chosen_point, chosen_direction, got)
            if not dr.any(active & ~got):
                break
        return mi.Ray3f(chosen_point + chosen_direction * 2e-3, -chosen_direction), got

    def _readdress_reads(self, reads, cls, arm, seed, K):
        """Choose one entry per original probe replica; preserve camera lanes and throughput."""
        mask = reads["cls"] == cls
        expanded = {key: np.repeat(reads[key][mask], K, axis=0)
                    for key in ("p", "w", "surf", "pid", "thr", "pix", "launch", "cls")}
        expanded["spp"] = reads["spp"]
        expanded["thr"] /= K
        count = len(expanded["cls"])
        for lo in range(0, count, 1 << 18):
            s = slice(lo, lo + (1 << 18))
            rng = Rng(seed * 11717 + lo + 19, len(expanded["cls"][s]))
            p = vectors(expanded["p"][s], mi.Point3f)
            if cls == 2:
                w = vectors(expanded["w"][s], mi.Vector3f)
                surf = U(expanded["surf"][s].astype(np.uint32))
                p, w = self.sender_query(p, surf, w, arm, rng.next_1d(), rng.next_1d())
                dr.eval(p, w)
                expanded["w"][s] = np.asarray(w)
            else:
                pid = U(expanded["pid"][s].astype(np.uint32))
                chosen = pick(self.room(p, pid), rng.next_1d())
                p = dr.gather(mi.Point3f, self._room_centres, chosen)
                dr.eval(p, chosen)
                expanded["pid"][s] = np.asarray(chosen)
            expanded["p"][s] = np.asarray(p)
        return expanded

    def probe_arm(self, reads, cls, arm, seed, K, exact=False):
        name = f"c{cls}_{arm}"
        if not (reads["cls"] == cls).any() and cls == 2:
            return self.probe_reads_a(reads, [(name, 2, ("pt", 1, 1), None)], seed, K=K)[name]
        if not (reads["cls"] == cls).any():
            raise ValueError(f"No class-{cls} queries for {arm}")
        self.sender = arm.replace("R", "") if self.obj_diel and cls == 1 and arm not in ("B", "ref") else ""
        read, sender = (("SA", 1, 1), None) if cls == 2 else (("S1", 1, 1), ("SA", 1, 1))
        if exact:
            read, sender = (("pt", 1, 1), None) if cls == 2 else (("pt1", 1, 1), None)
        readdress = (cls == 2 and arm not in ("B", "ref")) or (cls == 1 and "R" in arm)
        effective = self._readdress_reads(reads, cls, arm, seed, K) if readdress else reads
        # The legacy reducer sizes launch arrays from all reads. Keep its original extent
        # after filtering and expansion by appending a non-contributing sentinel class.
        if readdress:
            for key, data in list(effective.items()):
                if key == "spp":
                    continue
                value = np.zeros_like(data[:1])
                if key == "launch":
                    value[0] = reads["launch"].max()
                effective[key] = np.concatenate((data, value), axis=0)
        out = self.probe_reads_a(effective, [(name, cls, read, sender)], seed,
                                 K=1 if readdress else K, chunk_reads=(1 << 17) * (K if readdress else 1))
        self.sender = ""
        return out[name]
