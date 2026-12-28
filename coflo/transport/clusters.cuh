// Clusters of patches for kernels (clusters.py): the trees over the patches of every surface, and what a cluster is from outside.
#pragma once
#include "../physical/kernel.cuh"

constexpr int CELLS = 16;               // the 4 x 4 cells of a patch (clusters.CELLS)

struct Clusters {
    int P, N, T;                        // patches; nodes: 0 .. P - 1 the patches themselves, then the clusters; texels along an edge of the map of directions
    const int *surface, *child;         // of a node: its surface; its two parts [N, 2], or -1
    const int *begin, *size;            // of a node: the first of its rows, and how many patches it has: a row for each of them
    const int *patch;                   // of a row: its patch. What a table says of a row and a texel stands at ``row_at``
    const float *ball;                  // of a node [N, 4]: a ball that holds it, in the world: centre, radius
    const float *middle, *axis;         // .. the middle of its area; the mean of its normals, with the cosine of the largest angle that one of them makes with it [N, 4]
    const float *section, *widest;      // .. the area by which it counts as an element of a link; the area of its largest patch
    const float *spread;                // .. how far from the ball's centre the middle of a patch lies at most
    const float *cell;                  // of a patch [P, CELLS, 9], in the world: the middle of each cell, the normal and the tangent there
    const float *share;                 // [P, CELLS]: the shares of the patch's area
    const float *area;                  // of a patch
    const float *turn;                  // of a surface [surfaces, 3, 3]: from the world to its rest frame
    const float *seen;                  // of a row and a texel: the area that its patch shows to somebody far away in this direction, without what the rest of the cluster hides of it
    const unsigned short *cells;        // .. the cells that he sees, as bits
    const float *shows;                 // of a node [N, T T]: the area that it shows, the sum over its rows
    const int *bins;                    // of a patch [P, T T]: the direction bin in which the direction of a texel lies, and the place in it (8, 12, 12 bits), in the frame of the cell that shows most area there; -1: the patch does not face it
};

// The place of the k-th patch of a node, and of a texel, in ``seen`` and ``cells``: texel after texel, so that all patches of a node lie side by side
FN size_t row_at(const Clusters &c, int node, int texel, int k) { return size_t(c.begin[node]) * c.T * c.T + size_t(texel) * c.size[node] + k; }

// ------------------------------------------------------------------------------------------------- directions
// The map of all directions onto a square of T x T texels (an octahedron, unfolded). Where a direction lies on it, in texels from the middle of the first one
FN void on_map(vec d, int T, float &x, float &y) {
    const float s = 1 / most(float(fabs(d.x) + fabs(d.y) + fabs(d.z)), 1e-30f), u = d.x * s, v = d.y * s;
    const bool under = d.z < 0;
    x = ((under ? (1 - fabsf(v)) * (u < 0 ? -1.f : 1.f) : u) * .5f + .5f) * T - .5f;
    y = ((under ? (1 - fabsf(u)) * (v < 0 ? -1.f : 1.f) : v) * .5f + .5f) * T - .5f;
}
FN vec direction(int i, int j, int T) {     // of the middle of a texel
    const float u = (2 * i + 1.f) / T - 1, v = (2 * j + 1.f) / T - 1, z = 1 - fabsf(u) - fabsf(v);
    const vec d = z < 0 ? vec{real((1 - fabsf(v)) * (u < 0 ? -1.f : 1.f)), real((1 - fabsf(u)) * (v < 0 ? -1.f : 1.f)), real(z)} : vec{real(u), real(v), real(z)};
    return 1 / norm(d) * d;
}
FN int texel(int i, int j, int T) {         // one beyond an edge is the one that the fold lays there
    if (i < 0) i = -1 - i, j = T - 1 - j;
    if (i >= T) i = 2 * T - 1 - i, j = T - 1 - j;
    if (j < 0) j = -1 - j, i = T - 1 - i;
    if (j >= T) j = 2 * T - 1 - j, i = T - 1 - i;
    return i * T + j;
}
struct Four {                               // the four texels around a direction, with their weights
    int k[4];
    float w[4];
    FN Four(float x, float y, int T) {
        const int i = int(floorf(x)), j = int(floorf(y));
        const float a = x - i, b = y - j;
        k[0] = texel(i, j, T), k[1] = texel(i, j + 1, T), k[2] = texel(i + 1, j, T), k[3] = texel(i + 1, j + 1, T);
        w[0] = (1 - a) * (1 - b), w[1] = (1 - a) * b, w[2] = a * (1 - b), w[3] = a * b;
    }
};
FN vec at_rest(const Clusters &c, int surface, vec d) {
    const float *m = c.turn + 9 * surface;
    return {m[0] * d.x + m[1] * d.y + m[2] * d.z, m[3] * d.x + m[4] * d.y + m[5] * d.z, m[6] * d.x + m[7] * d.y + m[8] * d.z};
}
FN vec from_rest(const Clusters &c, int surface, vec d) {
    const float *m = c.turn + 9 * surface;
    return {m[0] * d.x + m[3] * d.y + m[6] * d.z, m[1] * d.x + m[4] * d.y + m[7] * d.z, m[2] * d.x + m[5] * d.y + m[8] * d.z};
}
FN vec read(const float *x) { return {real(x[0]), real(x[1]), real(x[2])}; }

// the area that a cell of a patch shows in the direction d (in the frame of c.cell), if it is among ``cells``
FN float shown(const Clusters &c, int p, unsigned cells, vec d, int k) {
    if (!(cells >> k & 1)) return 0;
    const float *n = c.cell + (size_t(p) * CELLS + k) * 9 + 3;
    return c.area[p] * c.share[p * CELLS + k] * most(float(d.x * n[0] + d.y * n[1] + d.z * n[2]), 0.f);
}
