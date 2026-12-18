"""CoFLO continuation through surface and homogeneous-medium responses.

The boundary action generates outgoing flux weights. The world-space rays carry
that response to the next domain with their position and direction intact.
The scene and light adapters supply intersections, material addresses and
point-source data. The medium owns its flight up to the first exit.
"""

import math

import drjit as dr
import mitsuba as mi


def light_direction(p, light, index):
    delta = light.pos[index]-p
    distance = dr.maximum(dr.norm(delta), 1e-9)
    w = delta/distance
    in_cone = dr.dot(-w, light.axis[index]) > light.cc[index]
    return w, distance, light.rgb[index]/dr.sqr(distance), in_cone


class HomogeneousResponse:
    """An index-matched boundary with fitted extinction and RGB scattering."""

    def __init__(self, extinction, albedo, exit_distance):
        self.extinction = dr.opaque(mi.Float, float(extinction))
        self.albedo = mi.Color3f(*(dr.opaque(mi.Float, float(x)) for x in albedo))
        self.exit_distance = exit_distance

    def uncollided(self, p, d):
        length = self.exit_distance(p, d)
        return length, dr.exp(-self.extinction*length)

    def interact(self, scene, si, incoming, lights, rng, active):
        p, direction = mi.Point3f(si.p+incoming*1e-6), mi.Vector3f(incoming)
        beta, source = mi.Color3f(1), mi.Color3f(0)
        out, outgoing, throughput = mi.Point3f(si.p), mi.Vector3f(incoming), mi.Color3f(0)
        act, order = mi.Bool(active), mi.UInt32(0)
        loop = mi.Loop(name="CoFLO first-exit response",
                       state=lambda: (rng, p, direction, beta, source, out, outgoing, throughput, act, order))
        while loop(act & (order < 128)):
            boundary = self.exit_distance(p, direction)
            flight = -dr.log(dr.maximum(1.0-rng.next_float32(), 1e-12))/self.extinction
            collide = act & (flight < boundary)
            leave = act & ~collide
            out = mi.Point3f(dr.select(leave, p+direction*boundary, out))
            outgoing = mi.Vector3f(dr.select(leave, direction, outgoing))
            throughput = mi.Color3f(dr.select(leave, beta, throughput))
            p = mi.Point3f(p+direction*dr.minimum(flight, boundary))
            beta = mi.Color3f(beta*self.albedo)
            for j in range(lights.n):
                w, distance, irradiance, cone = light_direction(p, lights, j)
                chord, transmittance = self.uncollided(p, w)
                visible = collide & cone & (distance > chord+1e-5)
                shadow = mi.Ray3f(p+w*(chord+1e-4), w)
                shadow.maxt = dr.maximum(distance-chord-2e-4, 0)
                clear = visible & ~scene.ray_test(shadow, visible)
                source = mi.Color3f(source + dr.select(clear, beta*irradiance*transmittance/(4*math.pi), 0))
            direction = mi.Vector3f(mi.warp.square_to_uniform_sphere(mi.Point2f(rng.next_float32(), rng.next_float32())))
            act = collide
            order += 1
        return source, mi.Ray3f(out+outgoing*1e-4, outgoing), throughput


def surface_source(geometry, si, wi, lights, surface, mirror, on_mirror, volume, medium_shape, active):
    """A point-source sample at a surface with disjoint uncollided crossings."""
    scene = geometry.scene
    direct, through = mi.Color3f(0), mi.Color3f(0)
    for j in range(lights.n):
        w, distance, irradiance, cone = light_direction(si.p, lights, j)
        wo = si.to_local(w)
        on = active & cone & (wo.z > 1e-6)
        ray = si.spawn_ray_to(lights.pos[j])
        if volume is None:
            clear = on & ~scene.ray_test(ray, on)
            f_cos = surface.eval(wi, wo, clear & ~on_mirror) + mirror.eval(wi, wo, clear & on_mirror)
            direct += f_cos*irradiance
        else:
            first = scene.ray_intersect(ray, on)
            clear = on & ~first.is_valid()
            crossing = on & first.is_valid() & dr.eq(geometry.shape_id(first), medium_shape)
            chord, transmittance = volume.uncollided(first.p+w*1e-6, w)
            continued = mi.Ray3f(first.p+w*(chord+1e-4), w)
            continued.maxt = dr.maximum(distance-first.t-chord-2e-4, 0)
            clear_exit = crossing & ~scene.ray_test(continued, crossing)
            f_cos = surface.eval(wi, wo, clear | clear_exit)
            direct += dr.select(clear, f_cos*irradiance, 0)
            through += dr.select(clear_exit, f_cos*irradiance*transmittance, 0)
    return direct, through


def trace(geometry, materials, ray, lights, rng, depth, mirror=None, mirror_material=None,
          volume=None, medium_shape=None):
    """Camera transport with separate first, second and higher events.

    learned holds the radiance whose path contains a fitted response. A
    ballistic pass counts as one domain event by the fixture's contract.
    """
    out = [mi.Color3f(0) for _ in range(4)]
    beta, alive, used = mi.Color3f(1), mi.Bool(True), mi.Bool(False)
    scene = geometry.scene
    for event in range(1, depth+1):
        si = scene.ray_intersect(ray, alive)
        alive &= si.is_valid() & (si.wi.z > 1e-6)
        shape = geometry.shape_id(si)
        surface, material = materials(si, shape, ray.d, alive)
        wi = dr.select(alive, si.wi, mi.Vector3f(0, 0, 1))
        on_mirror = alive & dr.eq(material, mirror_material) if mirror is not None else mi.Bool(False)
        on_volume = alive & dr.eq(shape, medium_shape) if volume is not None else mi.Bool(False)
        u1, u2 = rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32())
        on_surface = alive & ~on_volume
        source, ballistic = surface_source(geometry, si, wi, lights, surface, mirror, on_mirror, volume,
                                           medium_shape, on_surface)
        if volume is not None:
            scattered, volume_ray, volume_weight = volume.interact(scene, si, ray.d, lights, rng, on_volume)
            source += scattered
        used = used | on_mirror | on_volume
        bucket = min(event-1, 2)
        out[bucket] += beta*source
        out[3] += dr.select(used, beta*source, 0)
        if volume is not None and event < depth:
            out[min(event, 2)] += beta*ballistic
            out[3] += beta*ballistic
        if event == depth:
            break
        wo, _, weight, valid = surface.sample(wi, u1, u2, on_surface & ~on_mirror)
        if mirror is not None:
            mirror_wo, _, mirror_weight, mirror_valid = mirror.sample(wi, u2, on_mirror)
            wo = dr.select(on_mirror, mirror_wo, wo)
            weight = dr.select(on_mirror, mirror_weight, weight)
            valid = dr.select(on_mirror, mirror_valid, valid)
        surf_ray = si.spawn_ray(si.to_world(wo))
        if volume is not None:
            surf_ray.o = dr.select(on_volume, volume_ray.o, surf_ray.o)
            surf_ray.d = dr.select(on_volume, volume_ray.d, surf_ray.d)
            weight = dr.select(on_volume, volume_weight, weight)
            valid = dr.select(on_volume, dr.max(volume_weight) > 0, valid)
        beta = mi.Color3f(dr.select(valid, beta*weight, 0))
        alive = alive & valid
        ray = surf_ray
        dr.eval(beta, alive, used, ray, rng)
    return out
