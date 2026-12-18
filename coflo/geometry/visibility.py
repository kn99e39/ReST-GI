"""Free-space visibility for surface and index-matched boundary queries."""

import drjit as dr
import mitsuba as mi


RAY_EPSILON = 1e-5


def visibility(scene, origin, direction, distance, active, sphere, sphere_ptr):
    shadow = mi.Ray3f(origin+direction*RAY_EPSILON,direction)
    shadow.maxt = dr.maximum(distance-2*RAY_EPSILON,0.)
    if sphere is None:
        return active & ~scene.ray_test(shadow,active), mi.Float(0.)
    hit = scene.ray_intersect(shadow,active)
    crossing = active & hit.is_valid() & dr.eq(hit.shape,sphere_ptr)
    safe_p = dr.select(crossing,hit.p,sphere.center)
    length, factor = sphere.ballistic(safe_p+direction*RAY_EPSILON,direction)
    tail = mi.Ray3f(safe_p+direction*(length+2*RAY_EPSILON),direction)
    tail.maxt = dr.maximum(distance-hit.t-length-4*RAY_EPSILON,0.)
    verified = crossing & (distance>hit.t+length) & ~scene.ray_test(tail,crossing)
    return active & ~hit.is_valid(), dr.select(verified,factor,0)
