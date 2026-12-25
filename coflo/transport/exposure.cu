// The covered part of the patches: which of them an edit can change (ask), and a grid of points on each (cover). See exposure.py.
#include "../physical/shapes.cuh"

struct Charts {                         // the patches, in the rest frames of their surfaces
    const int *surface, *kind;          // of a patch: its surface; of a surface: its kind (shapes.KINDS)
    const real *chart;                  // [patches, 12]: on a plane corner, edges along u and v, normal; on a sphere the ranges of u and v (first, width)
    const real *stretch;                // [surfaces, 2, 3, 3]: of a sphere: from the unit sphere to the rest frame, for points and for normals
    const int *row;                     // of a patch on a mesh: its row in ``points``
    const real *points;                 // [rows, grid * grid, 2, 3]: point and normal
    const real *ball;                   // [patches, 4]: centre and radius of a ball that holds all that can cover the patch
    const real *size;                   // of a patch: the square root of its area
    const double *pose;                 // [surfaces, 4, 4]: from the rest frames to the world
    real lift, reach;                   // a point is covered by what the segment from lift to lift + reach above it meets (times size)
};

FN vec turn(const double *m, vec v) { return {real(m[0]) * v.x + real(m[1]) * v.y + real(m[2]) * v.z, real(m[4]) * v.x + real(m[5]) * v.y + real(m[6]) * v.z, real(m[8]) * v.x + real(m[9]) * v.y + real(m[10]) * v.z}; }
FN vec carry(const double *m, vec p) { return turn(m, p) + vec{real(m[3]), real(m[7]), real(m[11])}; }
FN vec times(const real *m, vec v) { return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z, m[6] * v.x + m[7] * v.y + m[8] * v.z}; }

// Whether a shape of another body is within a patch's reach, or was there before the edit: the cover of all other patches is what it was. Without
// ``body`` (nothing is known yet): whether any shape is
KERNEL ask(unsigned n, Charts C, Shapes B, Moves m, bool *out) {
    LANE(n);
    const int s = C.surface[lane], body = m.body ? m.body[s] : 0;
    const vec c = carry(C.pose + 16 * s, at(C.ball + 4 * lane));
    bool near = false;
    for (int b = 0; b < B.count && !near; ++b) {
        if (m.body ? m.by[b] == body : B.surface[b] == s && B.kind[b] != MESH) continue;
        for (int now = m.body ? 0 : 1; now < 2 && !near; ++now) {
            const real *x = now ? B.into + 12 * b : m.before + 12 * (body * B.count + b);
            const vec y = carry(x, c);                                  // how far outside [-1, 1]^3, in lengths of the world
            const vec d = {most(real(fabs(y.x)) - 1, 0_r) / norm(at(x)), most(real(fabs(y.y)) - 1, 0_r) / norm(at(x + 4)), most(real(fabs(y.z)) - (B.kind[b] == RECT ? 0 : 1), 0_r) / norm(at(x + 8))};
            near = norm(d) <= C.ball[4 * lane + 3];
        }
    }
    out[lane] = near;
}

// The covered points of a grid x grid of cell midpoints (u index first) on each of these patches: found, and their number. code, exposed: null, or
// Exposure.code and .e of an earlier state; ``other`` then says whether a patch's points are others than in it
KERNEL cover(unsigned n, Charts C, Shapes B, const int *patches, int grid, bool *found, int *count, const int *code, const bool *exposed, int *other) {
    LANE(n);
    const int k = lane / (grid * grid), cell = lane % (grid * grid), p = patches[k], s = C.surface[p];
    const real u = (cell / grid + .5_r) / grid, v = (cell % grid + .5_r) / grid;
    const real *c = C.chart + 12 * p;
    vec x, up;
    if (C.kind[s] == MESH) {
        const real *t = C.points + (size_t(C.row[p]) * grid * grid + cell) * 6;
        x = at(t), up = at(t + 3);
    } else if (C.kind[s] == SPHERE) {                                   // SurfaceCarrier's chart of the unit sphere
        const real angle = (c[0] + u * c[1]) * (2 * PI) - PI, y = between(2 * (c[2] + v * c[3]) - 1, -1_r, 1_r), r = sqrt(most(1 - y * y, 0_r));
        const vec q = {r * real(cos(angle)), y, r * real(sin(angle))};
        x = times(C.stretch + 18 * s, q), up = times(C.stretch + 18 * s + 9, q);
    } else {
        x = at(c) + u * at(c + 3) + v * at(c + 6), up = at(c + 9);
    }
    up = turn(C.pose + 16 * s, up);
    up = (C.size[p] / norm(up)) * up;
    const vec from = carry(C.pose + 16 * s, x) + C.lift * up, way = C.reach * up;
    bool hit = false;
    for (int b = 0; b < B.count && !hit; ++b) {
        const int kind = B.kind[b];
        if (kind != MESH && B.surface[b] == s) continue;                // a convex or flat surface covers nothing of itself
        const vec o = carry(B.into + 12 * b, from), d = turn(B.into + 12 * b, way);
        if (kind != MESH) hit = meets(kind, o, d, 0, 1);
        else if (B.mesh && meets(BOX, o, d, 0, 1)) hit = !passes(B.mesh[b], o, d, 0, 1);
    }
    found[lane] = hit;
    if (hit) atomicAdd(count + k, 1);
    if (code && hit != (code[p] == -2 || (code[p] >= 0 && !exposed[size_t(code[p]) * grid * grid + cell]))) other[k] = 1;
}
