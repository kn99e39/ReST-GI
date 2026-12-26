"""tracer_core_check.py <out.json> [parts ..]: the scene for kernels (coflo.physical.scene_kernel) on the Dining Room, against Mitsuba.

    hits        a million rays, of the camera and scattered at random from where rays land: the share that meets another shape or triangle than Mitsuba's ray, and the
                differences of the distance, the point, the normals, the tangent and the texture coordinates
    materials   every BSDF of the room at texture coordinates of its hits, for random pairs of directions: value, density and diffuse reflectance against the plugin
    sky         the environment's radiance and the density of its directions against the plugin, a million directions
    shadows     segments between points of the surfaces, and rays that leave them: free or not, against Mitsuba's ray_test
    moved       hits and shadows again after the five groups moved and follow()
    follow      what follow() costs: with the moving shapes named at set-up, and without
    time        four million rays with the surface at the hit and one evaluation of its material, in one launch; the same work by Mitsuba
    address     the carrier's address of the camera's hits in the kernel that traces them, against a second launch, and their times
    direct      the light of one bounce along the camera's rays, by the kernels' samplers and by Mitsuba's direct integrator

Run through results/coflo150a/dining.sh (alone on the GPU, memory bounded). Without parts: all of them."""
import faulthandler
import json
import sys
import time

import dining                                                           # first
import drjit as dr
import mitsuba as mi
import numpy as np
import torch
from coflo.physical import scene_kernel as sk
from coflo.physical.interop import to_dr3, to_torch3, to_torch_rgb

faulthandler.enable()
F32 = torch.float32
out_path, parts = sys.argv[1], set(sys.argv[2:]) or {"hits", "materials", "sky", "shadows", "moved", "follow", "time", "address", "direct"}
said, wait = {}, torch.cuda.synchronize


def say(key, text, **numbers):
    said[key] = numbers
    print(f"[{key}] {text}", flush=True)


def timed(work, times=9, warm=2):
    """The median time of ``work`` in milliseconds, each run awaited."""
    took = []
    for k in range(warm + times):
        wait(); t0 = time.perf_counter(); work(); wait()
        took.append(1e3 * (time.perf_counter() - t0))
    return float(np.median(took[warm:]))


t0 = time.time()
room = dining.Room(512, 512, .8, log=lambda s: None)
a, car = room.adapter, room.carrier
movers = sorted({name for names, _, _ in dining.moves() for name in names})
t1 = time.time()
ok, why = sk.supported(a)
t2 = time.time()
say("gate", f"room {t1 - t0:.1f} s; supported: {ok} {why}; the gate took {t2 - t1:.1f} s", supported=ok, why=why, seconds=t2 - t1)
if not ok:
    json.dump(said, open(out_path, "w"), indent=1)
    dining.end(1)
ks = sk.KernelScene(a, car, loose=movers)
wait()
say("scene", f"KernelScene in {time.time() - t2:.2f} s: {len(ks.shape_ids)} shapes, {int(ks.parts.first_face[-1]):,} triangles, {len(ks.material_ids)} materials, {ks.parts.textures} textures,"
    f" {len(ks.parts.emitters)} emitters; {len(ks.loose)} shapes with a structure of their own ({' '.join(ks.shape_ids[k] for k in ks.loose)}); the gate's measurement, largest: {max(ks.measured.values()):.1e}", seconds=time.time() - t2,
    shapes=len(ks.shape_ids), triangles=int(ks.parts.first_face[-1]), measured=ks.measured)


def ray_sets(seed, bounces=3):
    """[(o, d, Mitsuba's surface interaction)]: the camera's rays, and three times the rays scattered at random from where the last ones landed (on either side of
    the surface that was met)."""
    ray, sets = a.rays(seed, 1)[0], []
    o, d = to_torch3(ray.o).to(F32).contiguous(), to_torch3(ray.d).to(F32).contiguous()
    for bounce in range(bounces + 1):
        si = a.scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)), ray_flags=mi.RayFlags.All, coherent=False)
        sets.append((o, d, si))
        gen = mi.PCG32(size=len(o), initstate=seed + 17 + bounce)
        w = mi.warp.square_to_uniform_sphere(mi.Point2f(gen.next_float32(), gen.next_float32()))
        w = dr.select((gen.next_float32() < .9) & (w.z * si.wi.z < 0), -w, w)                    # nine in ten leave on the side that the ray came from
        new = si.spawn_ray(si.to_world(w))
        keep = torch.nonzero(si.is_valid().torch().bool())[:, 0]
        o, d = to_torch3(new.o)[keep].to(F32).contiguous(), to_torch3(new.d)[keep].to(F32).contiguous()     # (the rays as float32 tensors: what the kernels and Mitsuba both get)
    return sets


def against(name, sets):
    """The kernels' hits against Mitsuba's for sets of rays."""
    total = dict(rays=0, hits=0, other_shape=0, other_triangle=0)
    worst, where_worst = dict(distance=0., point=0., triangle_normal=0., shading_normal=0., tangent=0., uv=0.), {}
    for o, d, si in sets:
        which, where = ks.meets(o, d)
        valid, shape, prim = si.is_valid().torch().bool(), ks.shape_of(si), mi.Int32(si.prim_index).torch()
        same = (which[:, 0].long() == shape) & ((which[:, 1] == prim) | ~valid)
        total["rays"] += len(o); total["hits"] += int(valid.sum()); total["other_shape"] += int((which[:, 0].long() != shape).sum())
        total["other_triangle"] += int(((which[:, 0].long() == shape) & valid & (which[:, 1] != prim)).sum())
        both, w, t = same & valid, where.double(), si.t.torch().double()
        firm = (((which[:, 5] & sk.MAPPED) != 0) | (w[:, 6].abs() > 1e-4))                          # (see scene_kernel.cuh, tangent)
        uv = torch.stack((si.uv.x.torch(), si.uv.y.torch()), 1).double()
        for key, ours, theirs, rows in (("distance", w[:, :1] / t[:, None].clamp_min(1e-6), torch.ones_like(t)[:, None], both), ("point", w[:, 1:4], to_torch3(si.p), both),
                                        ("triangle_normal", w[:, 4:7], to_torch3(si.n), both), ("shading_normal", w[:, 7:10], to_torch3(si.sh_frame.n), both),
                                        ("tangent", w[:, 10:13], to_torch3(si.sh_frame.s), both & firm), ("uv", w[:, 16:18], uv, both)):
            e = torch.where(rows, (ours - theirs).abs().max(1).values, 0.)
            if float(e.max()) > worst[key]:
                worst[key], where_worst[key] = float(e.max()), ks.shape_ids[int(which[int(e.argmax()), 0])]
        if total["other_shape"] and "shapes" not in where_worst:
            k = torch.nonzero(which[:, 0].long() != shape)[:6, 0].tolist()
            where_worst["shapes"] = [(ks.shape_ids[int(which[i, 0])] if int(which[i, 0]) >= 0 else None, ks.shape_ids[int(shape[i])] if int(shape[i]) >= 0 else None,
                                      float(where[i, 0]), float(si.t.torch()[i])) for i in k]
    say(name, f"{total['rays']:,} rays, {total['hits']:,} hits: another shape on {total['other_shape']}, another triangle of the same shape on {total['other_triangle']}"
        f" (share {(total['other_shape'] + total['other_triangle']) / total['rays']:.2e}); largest differences where both agree: distance (relative) {worst['distance']:.1e},"
        f" point {worst['point']:.1e}, normal of the triangle {worst['triangle_normal']:.1e}, shading normal {worst['shading_normal']:.1e}, tangent {worst['tangent']:.1e}, uv {worst['uv']:.1e};"
        f" at {where_worst}", **total, **worst, where=where_worst)


def shadows(name, sets, seed=3):
    """Whether ways are free, against Mitsuba's ray_test: segments from the points that rays left to the points where other rays landed, and the rays themselves cut
    short at random."""
    differ = count = free = 0
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for o, d, si in sets[1:]:
        valid = si.is_valid().torch().bool()
        target = to_torch3(si.p)[valid]
        target = target[torch.randperm(len(target), generator=gen, device="cuda")][:len(o)]
        m = min(len(o), len(target))
        way = target[:m] - o[:m].double()
        length = way.norm(dim=1)
        cases = [(o[:m], (way / length[:, None]).to(F32).contiguous(), (length * (1 - 1e-3)).to(F32).contiguous()),
                 (o, d, (si.t.torch().double().clamp_max(1e3) * (.5 + torch.rand(len(o), generator=gen, device="cuda", dtype=torch.float64))).to(F32).contiguous())]
        for origin, direction, reach in cases:
            ray = mi.Ray3f(to_dr3(origin, mi.Point3f), to_dr3(direction))
            ray.maxt = mi.Float(reach)
            theirs, ours = ~a.scene.ray_test(ray).torch().bool(), ks.free_ways(origin.contiguous(), direction, reach)
            differ += int((ours != theirs).sum()); count += len(ours); free += int(theirs.sum())
    say(name, f"{count:,} segments, {free / count:.3f} of them free for Mitsuba: the kernels answer otherwise on {differ} (share {differ / count:.2e})", segments=count, free=free, differ=differ)


sets = ray_sets(7) if parts & {"hits", "materials", "shadows", "time"} else None
if "hits" in parts:
    against("hits", sets)

if "materials" in parts:
    n, worst_of_all = 200000, 0.
    which = torch.cat([ks.meets(o, d)[0] for o, d, _ in sets])
    where = torch.cat([ks.meets(o, d)[1] for o, d, _ in sets])
    gen = torch.Generator(device="cuda").manual_seed(5)
    for k, name in enumerate(ks.material_ids):
        kind, flags, matter = sk.KINDS[int(ks.parts.members["material"][k, 0])], int(ks.parts.members["material"][k, 1]), ks.parts.members["matter"][k]
        rows = torch.nonzero(which[:, 2] == k)[:, 0]
        if len(rows) >= 100:
            uv = where[rows[torch.randint(len(rows), (n,), generator=gen, device="cuda")], 16:18].contiguous()
        else:
            uv = torch.rand((n, 2), generator=gen, device="cuda", dtype=F32)
        wi, wo = sk.direction_pairs(n, float(matter[sk.F_ALPHA]) if kind != "diffuse" else None, seed=20 + k)
        value, density, reflectance = ks.responses(torch.full((n,), k, dtype=torch.int32, device="cuda"), uv, wi, wo)
        expected, pdf, colour = sk.plugin_response(a, ks.parts.bsdfs[k], uv, wi, wo)
        lit = expected.sum(1) > 0
        floor = 1e-3 * float(expected[lit].mean())
        e = (value - expected).abs() / expected.abs().clamp_min(floor)
        i = int(e.max(1).values.argmax())
        e_pdf = (density - pdf).abs() / pdf.abs().clamp_min(1e-3 * float(pdf[lit].mean()))
        e_colour = (reflectance - colour).abs() / colour.abs().clamp_min(1e-3)
        dark = float(value[~lit].abs().max()) if int((~lit).sum()) else 0.
        worst_of_all = max(worst_of_all, float(e.max()))
        texture = [int(x) for x in ks.parts.members["material"][k, 2:4]]
        say(f"material {name}", f"{kind}{' ggx' if flags & sk.GGX else ' beckmann' if kind != 'diffuse' else ''}{' two sides' if flags & sk.BOTH_SIDES else ''}{' nonlinear' if flags & sk.NONLINEAR else ''}"
            f" alpha {float(matter[sk.F_ALPHA]):.3g} textures {texture}; {len(rows):,} hits; value: largest relative error {float(e.max()):.1e}, median {float(e[lit].median()):.1e}"
            f" (largest at wi {[round(x, 4) for x in wi[i].tolist()]} wo {[round(x, 4) for x in wo[i].tolist()]} uv {[round(x, 4) for x in uv[i].tolist()]}: {[f'{x:.6g}' for x in value[i].tolist()]}"
            f" against {[f'{x:.6g}' for x in expected[i].tolist()]}); where the plugin gives nothing the kernels give at most {dark:.1e}; density: largest {float(e_pdf.max()):.1e}, median"
            f" {float(e_pdf[lit].median()):.1e}; diffuse reflectance: largest {float(e_colour.max()):.1e}; largest value {float(expected.max()):.3g}",
            kind=kind, hits=len(rows), value_largest=float(e.max()), value_median=float(e[lit].median()), density_largest=float(e_pdf.max()), density_median=float(e_pdf[lit].median()),
            reflectance_largest=float(e_colour.max()), where=dict(wi=wi[i].tolist(), wo=wo[i].tolist(), uv=uv[i].tolist(), ours=value[i].tolist(), theirs=expected[i].tolist()))
    say("materials", f"largest relative error of a value over all {len(ks.material_ids)} materials: {worst_of_all:.1e} (wanted: below 1e-4)", largest=worst_of_all)

if "sky" in parts:
    n = 1000000
    d = torch.nn.functional.normalize(torch.randn((n, 3), generator=torch.Generator(device="cuda").manual_seed(5), device="cuda", dtype=torch.float64), dim=1).to(F32).contiguous()
    L, density = ks.skies(d)
    expected, pdf = sk.plugin_sky(a, a.scene.environment(), d)
    chance = float(np.array(a.scene.pdf_emitter(mi.UInt32(ks.parts.sky))).reshape(-1)[0])
    e = (L - expected).abs() / expected.abs().clamp_min(1e-3 * float(expected.mean()))
    e_pdf = (density - chance * pdf).abs() / (chance * pdf).abs().clamp_min(1e-3 * float(pdf.mean()))
    i = int(e.max(1).values.argmax())
    say("sky", f"{n:,} directions: radiance, largest relative error {float(e.max()):.1e} (at {[round(x, 4) for x in d[i].tolist()]}: {[f'{x:.6g}' for x in L[i].tolist()]} against"
        f" {[f'{x:.6g}' for x in expected[i].tolist()]}), median {float(e.median()):.1e}, mean {float(e.mean()):.1e}, share above 1e-4: {float((e.max(1).values > 1e-4).double().mean()):.1e};"
        f" density of the direction: largest {float(e_pdf.max()):.1e}, median {float(e_pdf.median()):.1e}; radiance from {float(expected.min()):.3g} to {float(expected.max()):.4g}",
        radiance_largest=float(e.max()), radiance_median=float(e.median()), radiance_mean=float(e.mean()), density_largest=float(e_pdf.max()), density_median=float(e_pdf.median()))

if "shadows" in parts:
    shadows("shadows", sets)

if "moved" in parts:
    for step, v in enumerate(((.9, .15, .2, .3, .8), (.1, .8, .9, .9, .5))):
        room.place(v)
        wait(); t0 = time.perf_counter(); moved = ks.follow(); wait()
        took = 1e3 * (time.perf_counter() - t0)
        fresh = ray_sets(11 + step)
        say(f"moved {step}", f"the five groups at {v}: follow() {took:.2f} ms, moved: {moved}", ms=took)
        against(f"hits after move {step}", fresh)
        shadows(f"shadows after move {step}", fresh)
    room.place((0., 0., 0., 0., 0.))
    del fresh

if "follow" in parts:
    gen, took = np.random.default_rng(3), []
    for k in range(24):
        room.place(tuple(gen.random(5)))
        wait(); t0 = time.perf_counter(); ks.follow(); wait()
        took.append(1e3 * (time.perf_counter() - t0))
    one = []
    v = list(gen.random(5))
    for k in range(12):
        v[k % 5] = float(gen.random())
        room.place(tuple(v))
        wait(); t0 = time.perf_counter(); ks.follow(); wait()
        one.append(1e3 * (time.perf_counter() - t0))
    t0 = time.perf_counter(); plain = sk.KernelScene(a, car); wait(); made = 1e3 * (time.perf_counter() - t0)
    late = []
    for k in range(8):
        room.place(tuple(gen.random(5)))
        wait(); t0 = time.perf_counter(); plain.follow(); wait()
        late.append(1e3 * (time.perf_counter() - t0))
    nothing = timed(lambda: ks.follow())
    say("follow", f"follow() after all five groups moved: median {np.median(took[2:]):.2f} ms, largest {max(took[2:]):.2f} ms (first two calls {took[0]:.2f}, {took[1]:.2f}); after one group moved: median"
        f" {np.median(one):.2f} ms; when nothing moved: {1e3 * nothing:.1f} us; a KernelScene whose moving shapes were not named: made in {made:.1f} ms, its first follow() {late[0]:.2f} ms"
        f" (a new structure of what still stands, and one for each of the {len(movers)} shapes), the later ones median {np.median(late[1:]):.2f} ms",
        all_groups_ms=float(np.median(took[2:])), all_groups_largest_ms=float(max(took[2:])), one_group_ms=float(np.median(one)), nothing_ms=nothing, unnamed_first_ms=late[0],
        unnamed_later_ms=float(np.median(late[1:])), kernel_scene_ms=made)
    room.place((0., 0., 0., 0., 0.))
    ks.follow()
    del plain

if "time" in parts:
    ray = a.rays(3, 16)[0]
    o, d = to_torch3(ray.o).to(F32).contiguous(), to_torch3(ray.d).to(F32).contiguous()
    n = len(o)
    to = torch.nn.functional.normalize(torch.randn((n, 3), generator=torch.Generator(device="cuda").manual_seed(1), device="cuda"), dim=1).contiguous()
    out, free = torch.empty(n, dtype=F32, device="cuda"), torch.empty(n, dtype=torch.bool, device="cuda")
    far = torch.full((n,), 1e30, dtype=F32, device="cuda")
    camera = timed(lambda: ks._run("vertex", n, o, d, to, out))
    lit = float((out > 0).double().mean())
    camera_free = timed(lambda: ks._run("free_ways", n, o, d, far, free))
    so, sd = (torch.cat([s[k] for s in sets[1:]] * 6)[:n].contiguous() for k in (0, 1))
    scattered = timed(lambda: ks._run("vertex", n, so, sd, to, out))
    scattered_free = timed(lambda: ks._run("free_ways", n, so, sd, far, free))

    def by_mitsuba(origin, direction):
        si = a.scene.ray_intersect(mi.Ray3f(to_dr3(origin, mi.Point3f), to_dr3(direction)), ray_flags=mi.RayFlags.All, coherent=False)
        value = si.bsdf().eval(mi.BSDFContext(), si, si.to_local(to_dr3(to)), si.is_valid())
        dr.eval(value)
    mitsuba_camera, mitsuba_scattered = timed(lambda: by_mitsuba(o, d), 5, 2), timed(lambda: by_mitsuba(so, sd), 5, 2)
    say("time", f"{n:,} rays in one launch, the first hit, the surface there and one evaluation of its material (median of 9, awaited): the camera's rays {camera:.2f} ms, rays scattered"
        f" from the surfaces {scattered:.2f} ms ({lit:.2f} of the camera's lanes evaluate a material towards a lit side); only whether the way is free: {camera_free:.2f} ms and"
        f" {scattered_free:.2f} ms; the same work by Mitsuba (ray_intersect and bsdf.eval, recorded by Dr.Jit at every launch): {mitsuba_camera:.1f} ms and {mitsuba_scattered:.1f} ms",
        rays=n, camera_ms=camera, scattered_ms=scattered, camera_free_ms=camera_free, scattered_free_ms=scattered_free, mitsuba_camera_ms=mitsuba_camera, mitsuba_scattered_ms=mitsuba_scattered)
    del o, d, to, out, free, far, so, sd

if "address" in parts:
    ray = a.rays(5, 1)[0]
    o, d = to_torch3(ray.o).to(F32).contiguous(), to_torch3(ray.d).to(F32).contiguous()

    def two_launches():
        which, where = ks.meets(o, d)
        on = torch.nonzero(which[:, 4] >= 0)[:, 0]
        return on, car.address(which[on, 4].long(), where[on, 1:4].double(), -d[on].double(), which[on, 1].long())
    patch, bins, q, cosine, hit = ks.addressed(o, d)
    on, expected = two_launches()
    answered = patch[on] >= 0
    same = (patch[on] == expected[0]) & (bins[on] == expected[1])
    one, two = timed(lambda: ks.addressed(o, d)), timed(two_launches)
    say("address", f"{len(o):,} rays of the camera, {len(on):,} hits on carrier surfaces: the kernel that traces the ray addresses {int(answered.sum()):,} of them ({int((patch[on] == -2).sum())} left to"
        f" the charts); the same patch and bin as the carrier's address of the hit on {int((same & answered).sum()):,}, largest difference of q {float((q[on] - expected[2])[answered].abs().max()):.1e};"
        f" one launch {one:.2f} ms, against the hits and then SurfaceCarrier.address {two:.2f} ms", hits=len(on), answered=int(answered.sum()), same=int((same & answered).sum()), one_ms=one, two_ms=two)

if "direct" in parts:
    ray = a.rays(9, 1)[0]
    o, d = to_torch3(ray.o).to(F32).contiguous(), to_torch3(ray.d).to(F32).contiguous()
    n, samples, passes = len(o), 4, 8
    which = ks.meets(o, d)[0]
    ours = torch.zeros((n, 3), dtype=torch.float64, device="cuda")
    for k in range(passes):
        ours += ks.direct(o, d, samples=samples, seed=100 + k).double() / passes
    launch = timed(lambda: ks.direct(o, d, samples=samples, seed=1), 5, 1)
    integrator, sampler = mi.load_dict(dict(type="direct", emitter_samples=samples, bsdf_samples=samples)), mi.load_dict(dict(type="independent"))
    sampler.seed(77, n)
    theirs, t0 = torch.zeros((n, 3), dtype=torch.float64, device="cuda"), time.perf_counter()
    for _ in range(passes):
        theirs += to_torch_rgb(integrator.sample(a.scene, sampler, mi.RayDifferential3f(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d))), None, True)[0]) / passes
    wait(); mitsuba_pass = 1e3 * (time.perf_counter() - t0) / passes
    rows, largest = [], 0.
    for k, name in enumerate(ks.material_ids):
        m = which[:, 2] == k
        if int(m.sum()) < 500:
            continue
        x, y = ours[m], theirs[m]
        noise = ((x - y).var(0) / len(x)).sqrt()
        z = ((x.mean(0) - y.mean(0)) / noise.clamp_min(1e-12)).tolist()
        largest = max(largest, max(abs(v) for v in z))
        rows.append(f"{name} ({int(m.sum()):,} rays): mean {[round(v, 4) for v in y.mean(0).tolist()]}, difference in its noise {[round(v, 2) for v in z]}, noise by mean {float((noise / y.mean(0)).max()):.3f}")
    whole = ((ours - theirs).var(0) / n).sqrt()
    z = ((ours.mean(0) - theirs.mean(0)) / whole).tolist()
    say("direct", f"{n:,} rays of the camera, {samples} draws towards the emitters and {samples} from the material, {passes} times: the image's mean {[round(v, 5) for v in theirs.mean(0).tolist()]} by Mitsuba's"
        f" direct integrator, the kernels' {[round(v, 5) for v in ours.mean(0).tolist()]}: difference in its noise {[round(v, 2) for v in z]} (noise by mean {float((whole / theirs.mean(0)).max()):.4f});"
        f" by material the largest is {largest:.2f}; a launch of the kernel {launch:.2f} ms, a pass of Mitsuba's {mitsuba_pass:.0f} ms\n   " + "\n   ".join(rows), z=z, largest=largest, launch_ms=launch,
        mitsuba_pass_ms=mitsuba_pass)

json.dump(said, open(out_path, "w"), indent=1)
print(dining.bound(), flush=True)
dining.end()
