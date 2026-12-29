"""The borders between patches of a curved mesh for a reader that looks at them (coflo.transport.borders): what meets, how far the read light jumps from patch to patch, and that directions are brought
from one patch's frame to the other's."""
import math
import unittest
from unittest import mock

import numpy as np
import torch

from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.borders import ROUNDS, SMOOTH, means, meetings
from tests.test_coflo_mesh_carrier import cube

DT, S = torch.float64, 5


def vase(rings=48, segments=72):
    """An open surface of revolution about the z axis with a belly and a neck, and its normals."""
    z = np.linspace(0., 1.4, rings + 1)
    r, slope = .38 + .16 * np.sin(4 * z + .4), .64 * np.cos(4 * z + .4)
    ph = 2 * np.pi * np.arange(segments) / segments
    V = np.stack((r[:, None] * np.cos(ph), r[:, None] * np.sin(ph), np.broadcast_to(z[:, None], (rings + 1, segments))), -1).reshape(-1, 3)
    N = np.stack((np.broadcast_to(np.cos(ph), (rings + 1, segments)), np.broadcast_to(np.sin(ph), (rings + 1, segments)), np.broadcast_to(-slope[:, None], (rings + 1, segments))), -1).reshape(-1, 3)
    at = lambda i, j: i * segments + j % segments
    F = [t for i in range(rings) for j in range(segments) for t in ((at(i, j), at(i, j + 1), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i + 1, j)))]
    return MeshData(V, np.array(F), N / np.linalg.norm(N, axis=1, keepdims=True))


def carrier(mesh, size, device="cpu"):
    return SurfaceCarrier([SurfaceSpec("s", "mesh", tuple(np.eye(4).reshape(-1).tolist()), size, mesh=mesh)], device=device)


def light(x, n):
    """A light on the surface that is smooth where the surface is: of two far sources and an even sky, and of a near one."""
    out = torch.full_like(x[:, 0], .3)
    for d, s in (((.6, .3, .74), 1.), ((-.8, .1, .59), .6)):
        out = out + s * (n @ torch.tensor(d, dtype=DT, device=x.device)).clamp_min(0)
    way = torch.tensor([1.1, .2, .9], dtype=DT, device=x.device) - x
    r = torch.linalg.norm(way, dim=1)
    return out + .5 * ((way * n).sum(1) / r).clamp_min(0) / r ** 2


def lumped(car, f, K=32):
    """[NP, S^2]: the lumped values at the nodes: the means over their hats, by the area, of f(points, normals)."""
    chart, n = car.mesh_chart("s"), car.NP
    g = (torch.arange(K, dtype=DT) + .5) / K
    u, v, p = g.repeat_interleave(K).repeat(n), g.repeat(K).repeat(n), torch.arange(n).repeat_interleave(K * K)
    x, _, normal = chart.points(p, u, v)
    hat = lambda t: (1 - (t[:, None] * (S - 1) - torch.arange(S, dtype=DT)).abs()).clamp_min(0)
    w = ((hat(u)[:, :, None] * hat(v)[:, None, :]).reshape(-1, S * S) * chart.density(p, u)[:, None]).view(n, K * K, -1)
    return torch.einsum("pkn,pk->pn", w, f(x, normal).view(n, -1)) / w.sum(1)


def read(values, p, u, v):
    """The values of nodes [NP, S^2] between them, at places of patches."""
    x, y, t = u * (S - 1), v * (S - 1), values.view(-1, S, S)
    i, j = x.long().clamp_max(S - 2), y.long().clamp_max(S - 2)
    f, g = x - i, y - j
    return (1 - f) * ((1 - g) * t[p, i, j] + g * t[p, i, j + 1]) + f * ((1 - g) * t[p, i + 1, j] + g * t[p, i + 1, j + 1])


def common_borders(car, M=33):
    """Places on either side of the borders inside of the surface: (patch, u, v) of the first, the same of the second, the length of the border that each stands for."""
    chart, n, e = car.mesh_chart("s"), car.NP, 1e-4
    a = torch.linspace(e, 1 - e, M, dtype=DT)
    lo, hi = torch.full_like(a, e), torch.full_like(a, 1 - e)
    p, u, v = torch.arange(n).repeat_interleave(4 * M), torch.cat((lo, hi, a, a)).repeat(n), torch.cat((a, a, lo, hi)).repeat(n)
    x, _, normal = chart.points(p, u, v)
    d = torch.cdist(x, x)
    d[p[:, None] == p[None]] = math.inf
    gap, k = d.min(1)
    on = torch.nonzero((gap < .006 * torch.sqrt(car.patch_area[p])) & ((normal * normal[k]).sum(1) > .995))[:, 0]
    way = torch.linalg.norm(x.view(n, 4, M, 3).diff(dim=2), dim=3)
    length = torch.zeros(n, 4, M, dtype=DT)
    length[:, :, 1:] += way / 2
    length[:, :, :-1] += way / 2
    k = k[on]
    return (p[on], u[on], v[on]), (p[k], u[k], v[k]), length.reshape(-1)[on]


class MeetingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = carrier(vase(), .4)

    def rounds(self, values, times=ROUNDS):
        row, of, share, _ = means(self.car, S)
        for _ in range(times):
            new = values.reshape(-1).clone()
            new[torch.unique(row)] = 0
            values = new.index_add_(0, row, share * values.reshape(-1)[of])
        return values.view(-1, S * S)

    def test_a_node_takes_the_mean_of_what_meets_there(self):
        row, of, share, turn = means(self.car, S)
        total = torch.zeros(self.car.NP * S * S, dtype=DT).index_add_(0, row, share)
        self.assertLess(float((total[torch.unique(row)] - 1).abs().max()), 1e-12)
        self.assertGreater(float(share.min()), 0.)
        edge = lambda i: (i == 0) | (i == S - 1)
        for nodes in (row, of):                                                 # nothing but the borders has a part in it
            node = nodes % (S * S)
            self.assertTrue(bool((edge(node // S) | edge(node % S)).all()))
        open_ones = meetings(self.car, S)[0]
        self.assertGreater(len(torch.unique(open_ones)), 100)                   # most of the borders of a curved surface: the lattices do not match
        self.assertLess(float((self.rounds(torch.ones(self.car.NP, S * S, dtype=DT)) - 1).abs().max()), 1e-12)
        self.assertIs(meetings(self.car, S), meetings(self.car, S))             # (found once)

    def test_smooth_light_does_not_jump_from_patch_to_patch(self):
        values = lumped(self.car, light)
        a, b, length = common_borders(self.car)
        self.assertGreater(len(length), 1000)
        jump = lambda x: float(((read(x, *a) - read(x, *b)) ** 2 * length).sum().div(length.sum()).sqrt() / values.mean())
        chart = self.car.mesh_chart("s")
        true = light(*chart.points(*a)[::2])
        error = lambda x: float(((read(x, *a) - true) ** 2 * length).sum().div(length.sum()).sqrt() / values.mean())
        joined = self.rounds(values)
        print(f"\n  jump at the borders {jump(values):.4f} -> {jump(self.rounds(values, 1)):.4f} -> {jump(joined):.4f} of the mean, error there {error(values):.4f} -> {error(joined):.4f}")
        self.assertLess(jump(joined), .3 * jump(values))
        self.assertLess(error(joined), error(values))

    def test_patches_on_either_side_of_a_crease_stay_apart(self):
        car = carrier(cube(.5), .37)                                            # (its faces look in six directions; the patches of one face share its lattice lines)
        row, of, _, _ = means(car, S)
        n = car.mesh_chart("s").points(torch.arange(car.NP), torch.full((car.NP,), .5, dtype=DT), torch.full((car.NP,), .5, dtype=DT))[2]
        self.assertGreater(len(row), 100)
        self.assertGreater(float((n[row // (S * S)] * n[of // (S * S)]).sum(1).min()), math.cos(SMOOTH))


    def test_the_layers_of_a_shell_stay_apart(self):
        """Two surfaces of one mesh close above each other: with the same normals, and the back of the one behind the front of the other."""
        inner = vase()
        V, N, F = np.asarray(inner.vertices), np.asarray(inner.normals), np.asarray(inner.faces)
        for outward, two_sided in ((N, False), (-N, True)):
            outer = V + .012 * N, F if outward is N else F[:, ::-1]
            mesh = MeshData(np.concatenate((V, outer[0])), np.concatenate((F, outer[1] + len(V))), np.concatenate((N, outward)))
            car = SurfaceCarrier([SurfaceSpec("s", "mesh", tuple(np.eye(4).reshape(-1).tolist()), .4, mesh=mesh, two_sided=two_sided)], device="cpu")
            chart, (row, of, _, _) = car.mesh_chart("s"), meetings(car, S)
            half = torch.full((car.NP,), .5, dtype=DT)
            x = chart.points(torch.arange(car.NP), half, half)[0]
            r = torch.linalg.norm(x[:, :2], dim=1) - (.38 + .16 * torch.sin(4 * x[:, 2] + .4))              # how far outside of the inner one
            layer = (r > .005).long() + 2 * (torch.arange(car.NP) >= chart.G)
            self.assertEqual(len(torch.unique(layer)), 4 if two_sided else 2)
            self.assertGreater(len(row), 500)
            self.assertTrue(torch.equal(layer[row // (S * S)], layer[of // (S * S)]))


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class BordersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from coflo.transport.operator import AngularCompiler, SpatialWeights, rotation_operators
        from tests.test_coflo_split_states import glossy
        cls.car = car = carrier(vase(), .4, "cuda")
        torch.manual_seed(0)
        body = lambda wi: (torch.nn.functional.normalize(torch.randn(len(wi), 3, dtype=DT, device=wi.device), dim=1) + torch.tensor([0., 0., 1.], dtype=DT, device=wi.device), None, None)

        def coated(wi):
            """A glossy lobe over a diffuse body, half of the light for each."""
            wo, weight, up = glossy(wi)
            under = torch.nn.functional.normalize(body(wi)[0], dim=1)
            pick = torch.rand(len(wi), dtype=DT, device=wi.device)[:, None] < .5
            return torch.where(pick, wo, under), torch.where(pick, weight, torch.full_like(weight, .7)), torch.where(pick[:, 0], up, under[:, 2] > 0)
        cls.ops = rotation_operators({0: AngularCompiler(car.nz, car.nphi, 7, 11).compile([coated], 1024, seed=1)}, car)
        cls.spatial = SpatialWeights(car, 7, 5, lambda patch, q: (torch.zeros_like(patch), torch.ones(len(patch), 3, dtype=DT, device=patch.device)), per_node=64, seed=2, stratified=True)

    def response(self, reduce=.1, few=None):
        """few: [NP] bool: patches that hold their flux alone."""
        from coflo.transport import split_states as S
        with mock.patch.object(S, "worth", lambda car, patches, albedo, strayed, numbers, price: torch.where(few[patches], 0, len(numbers) - 1)):
            return S.SplitResponse(self.car, self.ops, self.spatial, reduce=reduce, price=None if few is None else 1.)

    def lit(self, response, radiance):
        """The incident split state of a light that arrives from every direction w of the world with radiance(points, normals, w)."""
        car, chart = self.car, self.car.mesh_chart("s")
        s, a, NB = 7, 7, car.NB
        g = lambda n: torch.arange(n, dtype=DT, device="cuda") / (n - 1)
        cut = lambda x: x.clamp(1e-5, 1 - 1e-5)
        state = response.incident()
        for p in range(car.NP):
            q = torch.stack([k.reshape(-1) for k in torch.meshgrid(g(s), g(s), torch.arange(NB, device="cuda").double(), g(a), g(a), indexing="ij")], 1)
            x, t, n = chart.points(torch.full((s * s,), p, dtype=torch.long, device="cuda"), cut(g(s).repeat_interleave(s)), cut(g(s).repeat(s)))
            place = torch.arange(s * s, device="cuda").repeat_interleave(NB * a * a)
            bins = q[:, 2].long()
            ring, sector = bins // car.nphi, bins % car.nphi
            z = torch.sqrt((ring / car.nz) ** 2 + q[:, 3] * (((ring + 1) / car.nz) ** 2 - (ring / car.nz) ** 2))
            ph, side = 2 * math.pi * (sector + q[:, 4]) / car.nphi - math.pi, torch.sqrt((1 - z * z).clamp_min(0))
            b = torch.linalg.cross(n, t)
            w = (side * torch.cos(ph))[:, None] * t[place] + (side * torch.sin(ph))[:, None] * b[place] + z[:, None] * n[place]
            # the flux on a node: radiance x the volume of its hat (halves at the ends of an axis) x area x projected solid angle
            half = lambda k, m: torch.where((k == 0) | (k == 1), .5, 1.) / (m - 1)
            flux = radiance(x[place], n[place], w) * half(q[:, 0], s) * half(q[:, 1], s) * half(q[:, 3], a) * half(q[:, 4], a) * car.patch_area[p] * car.bin_projected[bins]
            density = chart.density(torch.full((s * s,), p, dtype=torch.long, device="cuda"), g(s).repeat_interleave(s))[place]
            flux = (flux * density).view(s * s, NB * a * a)[:, :, None].expand(-1, -1, 3).float()
            split = response.split
            if bool(split.flat[p]):
                state.flat[split.row[p]] = flux.sum(1)
            for part, held in zip(split.parts, state.held):
                k = torch.nonzero(part.patches == p)[:, 0]
                if len(k):
                    held[k] = part.op.encode(flux.transpose(0, 1).contiguous()[None])
        return state

    def seen(self, state, place, towards):
        """The radiance that a read state sends from places (patch, u, v) of the surface into directions of the world."""
        p, u, v = (k.cuda() for k in place)
        _, t, n = self.car.mesh_chart("s").points(p, u, v)
        bins, zz, pf, cosine = self.car.direction_coords(towards, t, torch.linalg.cross(n, t), n)
        ones = torch.zeros(len(p), dtype=torch.long, device="cuda"), torch.ones(len(p), 3, device="cuda")
        return state.radiance(p, bins, torch.stack((u, v, zz, pf), 1), material=ones)[:, 0].double(), cosine

    def directions(self, place, seed=4):
        """A direction of the world above the surface for every place."""
        _, _, n = self.car.mesh_chart("s").points(*(k.cuda() for k in place))
        w = torch.randn(len(n), 3, dtype=DT, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        return torch.nn.functional.normalize(torch.nn.functional.normalize(w, dim=1) + 1.05 * n, dim=1)

    def test_the_numbers_of_a_neighbour_come_in_the_frame_of_the_node(self):
        """The same light from the world at all places: what a neighbour says of it is what the node says itself, once its frame is turned about the normal. (What is left is that the two say it for places a
        little way off the border, on either side, where the surface looks another way.)"""
        far = lambda x, n, w: 1 + 6 * (w @ torch.nn.functional.normalize(torch.tensor([.7, -.5, .5], dtype=DT, device="cuda"), dim=0)).clamp_min(0) ** 6
        k = torch.unique(meetings(self.car, S)[0])
        place = k // (S * S), (k % (S * S) // S).double() / (S - 1), (k % S).double() / (S - 1)
        w = self.directions(place)
        kept = self.car._meetings
        for reduce in (.1, 1e-9):                                               # waves, direction nodes
            response, off = self.response(reduce), {}
            light_ = self.lit(response, far)
            alone = response.readout().respond(light_)                          # not joined
            own = self.seen(alone, place, w)[0]
            for name, sign in (("turned", 1), ("turned the other way", -1), ("not turned", 0)):
                self.car.__dict__["_meetings"] = {S: (*kept[S][:3], sign * kept[S][3])}
                try:
                    joined = response.readout(borders=True).respond(light_).assemble()
                finally:
                    self.car.__dict__["_meetings"] = kept
                got = self.seen(joined, place, w)[0]
                off[name] = float(((got - own) ** 2).mean().sqrt() / own.mean())
            print(f"\n  {'waves' if reduce == .1 else 'direction nodes'}: {off}")
            self.assertLess(off["turned"], .65 * off["not turned"])
            self.assertLess(off["turned"], .65 * off["turned the other way"])

    def test_a_surface_reads_the_same_on_both_sides_of_a_border(self):
        """Also between a patch that holds its flux alone and one that holds the light by direction."""
        near = lambda x, n, w: 1 + 3 * torch.exp(-8 * (1 - (w * torch.nn.functional.normalize(torch.tensor([1.1, .2, .9], dtype=DT, device="cuda") - x, dim=1)).sum(1)))
        a, b, length = common_borders(carrier(vase(), .4))
        w, length = self.directions(a), length.cuda()
        few = torch.zeros(self.car.NP, dtype=torch.bool, device="cuda")
        few[::3] = True
        for name, some, bound in (("all by direction", None, .35), ("a third by their flux alone", few, .6)):
            response = self.response(few=some)
            light_ = self.lit(response, near)
            jump = []
            for borders in (False, True):
                state = response.readout(borders=borders).respond(light_).assemble()
                x, y = self.seen(state, a, w)[0], self.seen(state, b, w)[0]
                jump.append(float(((x - y) ** 2 * length).sum().div(length.sum()).sqrt() / x.mean()))
            print(f"\n  {name}: jump {jump[0]:.4f} -> {jump[1]:.4f} of the mean radiance")
            self.assertLess(jump[1], bound * jump[0])

    def test_what_a_state_with_borders_does_not_do(self):
        response = self.response()
        read_state = response.readout(borders=True)
        self.assertIsNone(response.readout().borders)
        self.assertFalse(read_state.flat_joins)                                 # the mesh is left to the borders
        state = read_state.respond(self.lit(response, lambda x, n, w: torch.ones_like(w[:, 0])))
        with self.assertRaises(ValueError):
            state.assemble(reconstruct=True)
        state.values                                                            # (written as direction nodes)
        with self.assertRaises(ValueError):
            state.assemble()


if __name__ == "__main__":
    unittest.main()
