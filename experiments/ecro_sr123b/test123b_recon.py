"""Focused deterministic and sampled contracts for the WL123B reconstruction."""
import json
import sys
from pathlib import Path

import numpy as np

from tracer123b_recon import Ctx, F, U, C, TA, TB, mi, dr, bilinear, gather, pick, vectors
from jobs123b_recon import J


def norm(x):
    return dr.normalize(x)


def run(source, out):
    tests = {}

    def check(name, condition, **details):
        tests[name] = {"pass": bool(condition), **details}
        if not condition:
            print("FAIL", name, details, flush=True)

    def metric(name, error, limit):
        check(name, error <= limit, error=float(error), limit=float(limit))

    xx = np.linspace(0.5, 7.5, 851, dtype=np.float32)
    yy = np.linspace(3.5, 0.5, 851, dtype=np.float32)
    grid = (2.1 * (np.arange(8) + 0.5)[None] + 0.32 * (np.arange(4)[:, None] + 0.5)).astype(np.float32).ravel()
    stencil = bilinear(F(xx), F(yy), 8, 4)
    metric("constant", np.max(abs(np.asarray(gather(F(np.ones(32, np.float32)), stencil)) - 1)), 2e-7)
    metric("linear", np.max(abs(np.asarray(gather(F(grid), stencil)) - (2.1 * xx + 0.32 * yy))), 5e-6)
    metric("source linearity", np.max(abs(np.asarray(gather(F(0.8 * grid + 0.55), stencil) -
                                                       (0.8 * gather(F(grid), stencil) + 0.55)))), 5e-6)
    cells = np.repeat(np.arange(32), 64)
    du = np.tile((np.arange(64) + 0.5) / 64, 32)
    spatial = bilinear(F((cells % 8 + du).astype(np.float32)), F((cells // 8 + 0.5).astype(np.float32)), 8, 4)
    evaluated = np.asarray(gather(F(grid), spatial)).reshape(32, -1).mean(1)
    metric("room uniform area integral on rectangular grid", abs(evaluated.sum() - grid.sum()), 5e-5)
    check("room cell means are generally changed", abs(evaluated[0] - grid[0]) > 0.1)

    # Deterministic stratified categorical quadrature. Address selection precedes
    # rejection, so samples represent the original conditional-valid bin means.
    n = 65536
    u = F((np.arange(n, dtype=np.float32) + 0.5) / n)
    for wl, view in (("S0", "ZC"), ("L1", "VTLL"), ("O0", "V0")):
        cfg = J.wl_cfg(source, wl)
        ctx = Ctx(cfg, J.view_cam(cfg, view), J.RES, root=str(out.parent / "lens_cache"))
        tag = wl[0]
        rpid = 13
        rp = ctx.L.PC[rpid] + 0.31 * ctx.L.PE1[rpid] - 0.22 * ctx.L.PE2[rpid]
        rp = mi.Point3f(*map(float, rp))
        rs = ctx.room(rp, U(rpid))
        room_values = F(np.random.default_rng(42).uniform(size=ctx.L.NRECT).astype(np.float32))
        selected = np.asarray(dr.gather(F, room_values, pick(rs, u)))
        expected = float(np.asarray(gather(room_values, rs))[0])
        metric(f"{tag} room deterministic vs mixture", abs(selected.mean() - expected), 8 / n)
        check(f"{tag} room same face",
              all(ctx.L.PRECT[int(np.asarray(j)[0])] == ctx.L.PRECT[rpid] for j, a in rs if float(np.asarray(a)[0]) > 0))
        if not ctx.obj_diel:
            continue
        if ctx.obj_sphere:
            sf = U(0)
            p = ctx.SC + C.R_SPH * norm(mi.Vector3f(-0.78, -0.24, 0.09))
        else:
            sf = U(1)
            point, _ = TB.LB.cap_point(ctx.L.LC, False, 0.34, 0.61)
            p = mi.Point3f(*point)
        w = norm(ctx.obj_normal(p, sf) + mi.Vector3f(0.55, 0.01, 0.4))
        st = ctx.spatial(p, sf, w, True)
        metric(f"{tag} spatial weight sum", abs(float(np.asarray(sum(a for _, a in st))[0]) - 1), 2e-7)
        check(f"{tag} nonnegative spatial weights", all(float(np.asarray(a)[0]) >= 0 for _, a in st))
        ns = ctx.n_slots1()
        values = F(np.random.default_rng(41).uniform(size=ns).astype(np.float32))
        expected = 0.0
        active_count = 0
        for cell, a in st:
            wt = float(np.asarray(a)[0])
            if wt <= 0:
                continue
            active_count += 1
            if ctx.obj_lens:
                check(f"{tag} same face {active_count}", int(ctx.L.SURF[ctx.L.NRECT + int(np.asarray(cell)[0])]) == 1)
            check(f"{tag} supported neighbour {active_count}", float(np.asarray(dr.dot(w, ctx._cell_frame(cell, 1)[2]))[0]) > 0)
            angular = ctx.angular(cell, w, True)
            metric(f"{tag} angular weight sum {active_count}", abs(float(np.asarray(sum(b for _, b in angular))[0]) - 1), 3e-7)
            expected += wt * float(np.asarray(gather(values, [(cell * C.NB + j, b) for j, b in angular]))[0])
            t, b, nn = ctx._cell_frame(cell, 1)
            expected_pc = ctx.bin_of(dr.dot(w, t), dr.dot(w, b), dr.dot(w, nn))
            check(f"{tag} frame rebinning {active_count}", np.array_equal(np.asarray(expected_pc), np.asarray(ctx.angular(cell, w, False)[0][0])))
        rng = np.random.default_rng(127)
        v = F(rng.permutation(np.asarray(u)))
        cell, bn = ctx.sender_slot(p, sf, w, "SA", u, v)
        empirical = np.asarray(dr.gather(F, values, cell * C.NB + bn))
        metric(f"{tag} sender deterministic vs mixture", abs(empirical.mean() - expected), 0.006)
        pq, wq = ctx.sender_query(p, sf, w, "SA", u, v)
        check(f"{tag} sender centre encoding preserves every selected slot",
              np.array_equal(np.asarray(ctx.slot(pq, sf, wq, 1, 1)), np.asarray(cell * C.NB + bn)))
        cell0, bin0 = ctx.sender_slot(p, sf, w, "B", F(0.37), F(0.64))
        check(f"{tag} reduces exactly to original slot",
              np.array_equal(np.asarray(cell0 * C.NB + bin0), np.asarray(ctx.slot(p, sf, w, 1, 1))))
        vals = F(np.random.default_rng(5).uniform(size=C.NB).astype(np.float32))
        cp = U(0)
        t, b, nn = ctx._cell_frame(cp, 1)

        def angle_value(raw):
            return float(np.asarray(gather(vals, ctx.angular(cp, norm(raw), True)))[0])

        metric(f"{tag} azimuth seam", abs(angle_value(-t + nn * 0.62 + b * 1e-6) -
                                          angle_value(-t + nn * 0.62 - b * 1e-6)), 1e-5)
        metric(f"{tag} angular pole", abs(angle_value(nn + t * 1e-5) - angle_value(nn + b * 1e-5)), 1e-5)
        if ctx.obj_sphere:
            def polar(p_):
                return float(np.asarray(gather(values, ctx.spatial(p_, U(0), mi.Vector3f(0, 1, 0), True)))[0])
            metric("S spatial pole", abs(polar(ctx.SC + C.R_SPH * norm(mi.Vector3f(1e-5, 1, 0))) -
                                         polar(ctx.SC + C.R_SPH * norm(mi.Vector3f(0, 1, 1e-5)))), 1e-5)
    result = {"all_pass": all(x["pass"] for x in tests.values()), "tests": tests}
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(sum(x["pass"] for x in tests.values()), "/", len(tests), flush=True)
    return result["all_pass"]


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "lens_cache").mkdir(exist_ok=True)
    raise SystemExit(0 if run(Path(sys.argv[1]), out) else 1)
