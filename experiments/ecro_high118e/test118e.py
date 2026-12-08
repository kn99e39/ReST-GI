"""Focused numerical tests for WL118E's physical measures and conditional fit."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import analyze118e as A
import trace118e as T
from spatial118e import LocalProjection


def fit_tests():
    keys = np.array([0, 0, 1, 1])
    responses = np.array([[2, 1, 0], [6, 1, 2], [0, 2, 3], [0, 2, 3]], dtype=float)
    w = np.ones_like(responses)
    w[1] = 3
    slots, fit = A.fitted(keys, w, responses)
    np.testing.assert_allclose(fit, [[5, 1, 1.5], [0, 2, 3]])
    _, fitted_scaled = A.fitted(keys, w, responses * 3)
    _, fitted_offset = A.fitted(keys, w, responses[:, ::-1])
    _, fitted_sum = A.fitted(keys, w, responses * 3 + responses[:, ::-1])
    np.testing.assert_allclose(fitted_sum, fitted_scaled + fitted_offset)
    fitted, covered = A.lookup(np.array([0, 1, 2]), slots, fit, np.ones((3, 3)))
    assert covered.tolist() == [True, True, False] and np.all(fitted[-1] == 1)
    # Equal native keys with differing response leave a finite empirical floor.
    result = A.query_error(responses, responses, fit[keys], fit[keys], np.sqrt(w), np.ones(4, bool))
    assert result["systematic_rel_rms"] > 0
    tilted = {"slot": np.array([0, 0]), "position": np.array([[.04, .01, .04], [.15, .01, .04]]),
              "local": np.array([[-.98, -.10, .06], [-.96, -.20, .18]])}
    key = A.subkeys(tilted, dict(patch_cell=.25, bins=64, nz=4, nphi=16))
    assert key["native_fit"][0] == key["native_fit"][1]
    assert key["spatial"][0] != key["spatial"][1]
    assert key["angular"][0] != key["angular"][1]
    return {"nonnegative_analytic_fit": True, "source_superposition": True, "heldout_fallback": True,
            "deliberate_native_slot_collision": True}


def projection_tests():
    g = SimpleNamespace(N=2, PCOS=np.array([.99, .90]), P_TOFF=np.array([0, 1]), P_TCNT=np.array([1, 1]),
                        T_V0=np.zeros((2, 3)), T_E1=np.array([[1, 0, 0], [1, 0, 0]]),
                        T_E2=np.array([[0, 1, 0], [0, 1, 0]]))
    projection = LocalProjection(g, 1, .93, .5)
    np.testing.assert_array_equal(projection.parent_ids, [1])
    counts = np.array([[4], [0], [1], [2], [0], [3]])
    sums = np.repeat(np.array([4, 0, 1, 4, 0, 9.]).reshape(-1, 1, 1), 3, axis=2)
    native, child, native_count = projection.tables(sums, counts)
    np.testing.assert_allclose(native.ravel()[::3], [1., 14 / 6])
    np.testing.assert_array_equal(native_count[:, 0], [4, 6])
    np.testing.assert_allclose(child.ravel()[::3], [1., 14 / 6, 1., 2., 14 / 6, 3.])
    zero_native, zero_child, _ = projection.tables(sums * 0, counts)
    assert np.all(zero_native == 0) and np.all(zero_child == 0)
    mix_native, mix_child, _ = projection.tables(2 * sums + sums[:, :, ::-1], counts)
    np.testing.assert_allclose(mix_native, 3 * native, rtol=2e-7)
    np.testing.assert_allclose(mix_child, 3 * child, rtol=2e-7)
    return dict(matched_count_and_sum=True, sparse_child_fallback=True, zero_source=True, source_superposition=True)


def gpu_tests():
    T.configure("bmw")
    mi, dr, P = T.mi, T.dr, T.P
    bins = dr.arange(P.U, P.NB)
    for offset in (.01, .5, .99):
        v = P.Ctx.dir_in_bin(bins, P.F(offset), P.F(1 - offset))
        np.testing.assert_array_equal(np.asarray(P.Ctx.bin_of(v.x, v.y, v.z)), np.arange(P.NB))
        np.testing.assert_allclose(np.asarray(dr.squared_norm(v)), 1, rtol=8 * np.finfo(np.float32).eps)
    z = np.array(P.Ctx.bin_of(P.F(1), P.F(0), P.F([-.5, -.05, .05])))
    assert np.all(z == z[0])
    with TemporaryDirectory(dir=Path.cwd() / "results/ecro_high118e") as temp:
        p = Path(temp)
        floor = "v -2 0 -2\nv -2 0 2\nv 2 0 2\nv 2 0 -2\nf 1 2 3\nf 1 3 4\n"
        ceil = "v -2 1 -2\nv 2 1 -2\nv 2 1 2\nv -2 1 2\nf 1 2 3\nf 1 3 4\n"
        (p / "floor.obj").write_text(floor)
        (p / "ceil.obj").write_text(ceil)
        xml = """<scene version="3.0.0">
        <default name="resx" value="80"/><default name="resy" value="45"/>
        <shape type="obj" id="floor"><string name="filename" value="floor.obj"/>
          <bsdf type="roughplastic"><float name="alpha" value="0.01"/>
            <rgb name="diffuse_reflectance" value="0.55, 0.42, 0.33"/></bsdf>
        </shape>
        <shape type="obj" id="ceil"><string name="filename" value="ceil.obj"/>
          <bsdf type="diffuse"><rgb name="reflectance" value="0.7, 0.6, 0.5"/></bsdf>
        </shape>
        </scene>"""
        (p / "test.xml").write_text(xml)
        ctx = P.Ctx(mi.load_file(str(p / "test.xml"), optimize=False))
        lr = type("Fixture", (), {"ctx": ctx, "gen_rays": T.L3.LR3.gen_rays})()
        cam = dict(origin=[0, .5, 0], target=[.3, 0, 0], up=[0, 0, 1], fov_deg=60)
        totals = []
        for color in ([4., 3., 2.], [1., 2., 3.], [5., 5., 5.], [0., 0., 0.]):
            lr.L = P.Lights([{"pos": [.1, .65, .2], "rgb": color}])
            size = (80, 45)
            n = np.prod(size).item()
            rng = T.rng_for(n, T.seed("bmw", 6), 0)
            ray, pix = lr.gen_rays(T.L3.sensor(cam, size), size, 1, rng)
            low1, low2, ray2, si2, _, _, _, thr, active, _ = T.prefix(lr, ray, rng)
            tail, _ = T.suffix(lr, ray2, si2, rng, active, thr)
            totals.append(np.array([T.scatter(c, pix, n).sum(0) for c in (low1, low2, *tail)]))
        np.testing.assert_allclose(totals[0] + totals[1], totals[2], rtol=2e-7, atol=1e-8)
        np.testing.assert_array_equal(totals[3], np.zeros_like(totals[3]))
        assert totals[0][2:].sum() > 0
        lr.L = P.Lights([{"pos": [.1, .65, .2], "rgb": [4., 3., 2.]}])
        identity = T.compare_identity(lr, cam, "bmw")
        assert max(row["rel_l1"] for row in identity.values()) <= 1e-5
    return dict(equal_solid_angle_bin_roundtrip=P.NB, horizon_clamping=True,
                roughplastic_fixture_event_identity=identity,
                roughplastic_fixture_event_rgb=totals[0].tolist(),
                point_source_superposition=True, point_source_zero=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = {"quadrature_fit": fit_tests(), "spatial_projection": projection_tests()}
    if args.gpu:
        data["transport_fixture"] = gpu_tests()
    if args.out:
        args.out.write_text(json.dumps(data, indent=2))
    print(json.dumps(data))


if __name__ == "__main__":
    main()
