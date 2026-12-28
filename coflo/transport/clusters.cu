// The tables of the clusters of patches: which cells of its patches a cluster shows, and how much area. See clusters.py. Everything here is in the rest frames of the surfaces.
#include "clusters.cuh"

// Which cells of its patch a row's cluster shows to somebody far away in the direction of a texel, as bits: those that face him, and of a cluster of several patches those before which nothing of the
// same mesh lies within the cluster's ball. mesh, into: of a surface its mesh (0: a shape that hides none of itself) and the matrix from its rest frame to that of the mesh. The lanes take the pairs (row, texel) from ``first`` on
KERNEL show(unsigned n, Clusters c, const int *row_node, const long long *mesh, const float *into, float lift, long long first, unsigned short *cells) {
    LANE(n);
    const int D = c.T * c.T, row = int((first + lane) / D), texel = int((first + lane) % D), node = row_node[row], p = c.patch[row], s = c.surface[p];
    const vec d = direction(texel / c.T, texel % c.T, c.T);
    const float *ball = c.ball + 4 * size_t(node), *m = into + 12 * s;
    const bool hides = mesh[s] && c.size[node] > 1;
    unsigned out = 0;
    for (int k = 0; k < CELLS; ++k) {
        const float *x = c.cell + (size_t(p) * CELLS + k) * 9;
        if (!(d.x * x[3] + d.y * x[4] + d.z * x[5] > 1e-6f)) continue;
        if (hides) {
            const vec from = vec{x[0], x[1], x[2]} + lift * d, y = {x[0] - ball[0], x[1] - ball[1], x[2] - ball[2]};
            const float along = dot(y, d), leave = -along + sqrtf(most(along * along - dot(y, y) + ball[3] * ball[3], 0.f)) - lift;
            const vec o = {m[0] * from.x + m[1] * from.y + m[2] * from.z + m[3], m[4] * from.x + m[5] * from.y + m[6] * from.z + m[7], m[8] * from.x + m[9] * from.y + m[10] * from.z + m[11]};
            const vec way = {m[0] * d.x + m[1] * d.y + m[2] * d.z, m[4] * d.x + m[5] * d.y + m[6] * d.z, m[8] * d.x + m[9] * d.y + m[10] * d.z};
            if (leave > 0 && !passes(mesh[s], o, way, 0, leave)) continue;
        }
        out |= 1u << k;
    }
    cells[row_at(c, node, texel, row - c.begin[node])] = (unsigned short)out;
}

// The area that every row shows in the direction of every texel
KERNEL areas(unsigned n, Clusters c, const int *row_node, float *seen) {
    LANE(n);
    const int D = c.T * c.T, row = lane / D, texel = lane % D, p = c.patch[row];
    const size_t at = row_at(c, row_node[row], texel, row - c.begin[row_node[row]]);
    const vec d = direction(texel / c.T, texel % c.T, c.T);
    float all = 0;
    for (int k = 0; k < CELLS; ++k) all += shown(c, p, c.cells[at], d, k);
    seen[at] = all;
}

// Where the direction of every texel lies in the bins of every patch (Clusters.bins)
KERNEL places(unsigned n, Clusters c, int nz, int nphi, int *bins) {
    LANE(n);
    const int D = c.T * c.T, p = lane / D, texel = lane % D;
    const vec d = direction(texel / c.T, texel % c.T, c.T);
    float most_area = 0;
    int front = -1;
    for (int k = 0; k < CELLS; ++k) {
        const float a = shown(c, p, 0xffff, d, k);
        if (a > most_area * (1 + 1e-5f)) most_area = a, front = k;          // (of equal ones the first)
    }
    bins[lane] = -1;
    if (front < 0) return;
    const float *x = c.cell + (size_t(p) * CELLS + front) * 9;
    const vec normal = read(x + 3), t = read(x + 6), b = cross(normal, t);
    const float z = between(float(dot(d, normal)), 0.f, 1.f), turn = (atan2f(dot(d, b), dot(d, t)) + 3.14159265358979f) / (2 * 3.14159265358979f) * nphi;
    const int ring = between(int(z * nz), 0, nz - 1), sector = between(int(floorf(turn)), 0, nphi - 1);
    const float low = float(ring) / nz, high = float(ring + 1) / nz;
    const auto twelve = [](float x) { return between(int(x * 4096), 0, 4095); };
    bins[lane] = int(unsigned(ring * nphi + sector) << 24 | twelve((z * z - low * low) / (high * high - low * low)) << 12 | twelve(turn - sector));
}

// .. and every node: the sum over its rows
KERNEL sums(unsigned n, Clusters c, float *shows) {
    LANE(n);
    const int D = c.T * c.T, node = lane / D, texel = lane % D;
    float all = 0;
    for (int k = 0; k < c.size[node]; ++k) all += c.seen[row_at(c, node, texel, k)];
    shows[lane] = all;
}

// The data of the trees and of the cells at new poses [surfaces, 4, 4] (rest frame to world), in double precision up to the last step: the numbers are those of the pose, whichever way led to it. A node has a ball, a middle and
// an axis (from [N, 11]: centre, radius, middle, axis, cosine), a cell a point, a normal and a tangent [P, CELLS, 9]
FN void moved(const double *m, const double *x, bool point, float *to) {
    for (int a = 0; a < 3; ++a) to[a] = float(m[4 * a] * x[0] + m[4 * a + 1] * x[1] + m[4 * a + 2] * x[2] + (point ? m[4 * a + 3] : 0.));
}
KERNEL stand_nodes(unsigned n, const double *pose, const int *surface, const double *from, float *ball, float *middle, float *axis) {
    LANE(n);
    const double *m = pose + 16 * surface[lane], *x = from + 11 * size_t(lane);
    moved(m, x, true, ball + 4 * lane), moved(m, x + 4, true, middle + 3 * lane), moved(m, x + 7, false, axis + 4 * lane);
    ball[4 * lane + 3] = float(x[3]), axis[4 * lane + 3] = float(x[10]);
}
KERNEL stand_cells(unsigned n, const double *pose, const int *surface, const double *from, float *cell) {
    LANE(n);
    const double *m = pose + 16 * surface[lane / CELLS], *x = from + 9 * size_t(lane);
    for (int k = 0; k < 3; ++k) moved(m, x + 3 * k, k == 0, cell + 9 * size_t(lane) + 3 * k);
}
