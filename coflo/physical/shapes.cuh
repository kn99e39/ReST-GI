// Shapes that stand in the way of a segment, for kernels: spheres, boxes and rectangles in closed form, meshes by the ray tracing units. A
// shape is tested in its own frame, where it is the unit sphere, [-1, 1]^3, [-1, 1]^2 at z = 0, or a mesh inside [-1, 1]^3.
#pragma once
#include "kernel.cuh"

enum { SPHERE, BOX, RECT, MESH };       // shapes.KINDS

struct Shapes {
    int count;
    const int *kind, *surface;          // surface: the number of the carrier's surface that the shape is, or below 0
    const real *into;                   // [count, 3, 4]: from the world to its own frame
    long long meshes;                   // all meshes together, for a ray in the world (ray_kernel.Group); 0: there are none
};

struct Moves {                          // what has moved since the last update (shapes.py)
    const int *body, *by;               // of a surface, of a shape: 0 if it has not moved, else the number of its body (-1: of no surface's)
    const real *before;                 // [bodies, shapes, 3, 4]: from the world that a body is in now, to the shapes' frames as they stood to it
};

FN vec at(const real *x) { return {x[0], x[1], x[2]}; }
FN vec turn(const real *m, vec v) { return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[4] * v.x + m[5] * v.y + m[6] * v.z, m[8] * v.x + m[9] * v.y + m[10] * v.z}; }
FN vec carry(const real *m, vec p) { return turn(m, p) + vec{m[3], m[7], m[11]}; }

FN real solid(real x) { return fabs(x) < 1e-30_r ? 1e-30_r : x; }       // for a division

// whether x + s d, 0 <= s <= 1, meets a shape of closed form (links.segment_hits). ``inside`` is the half size it is taken with, a
// little below 1, so that a segment which only touches it passes; ``small`` the same for the ends of the segment
FN bool meets(int kind, vec x, vec d, real small, real inside) {
    if (kind == SPHERE) {
        const vec c = x + between(-dot(x, d) / most(dot(d, d), 1e-30_r), 0_r, 1_r) * d;
        return dot(c, c) < inside;
    }
    if (kind == RECT) {
        const real s = -x.z / solid(d.z);
        return s > small && s < 1 - small && fabs(x.x + s * d.x) <= inside && fabs(x.y + s * d.y) <= inside;
    }
    const vec e = {1 / solid(d.x), 1 / solid(d.y), 1 / solid(d.z)};
    const vec a = {(-inside - x.x) * e.x, (-inside - x.y) * e.y, (-inside - x.z) * e.z}, b = {(inside - x.x) * e.x, (inside - x.y) * e.y, (inside - x.z) * e.z};
    const real near = most(most(least(a.x, b.x), least(a.y, b.y)), least(a.z, b.z)), far = least(least(most(a.x, b.x), most(a.y, b.y)), most(a.z, b.z));
    return near < far - small && far > small && near < 1 - small;
}
