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

// What the shapes are whose meshes a ray asks: which one a triangle belongs to, from which side a ray out of it meets it (KernelScene.sides), and which of Shapes it is, or -1. Null: not known
// closed: whether its triangles close it (KernelScene.closed)
struct Bodies { const int *owner; const unsigned char *side; const int *place; const bool *closed; };
FN bool from_within(const Bodies &w, const Hit &hit) {
    if (hit.prim < 0) return false;
    const int side = w.side[w.owner[hit.prim]];
    return side == 0 ? hit.back : side == 1 && !hit.back;
}
// Whether a point lies in a thing, of which the ray along its normal has met a side from within (first): in sixteen directions around the normal, too, a side is met from within before the way is AROUND times the size of
// the patch long. (The way is up to a thing's far side: a skirting board, a shelf, a hollow picture frame on a wall. In a room some of these ways are longer.) A thing can reach into the floor or the wall that it stands
// on: what is met from outside is passed if the thing itself, and nothing before it, is then met from within
// A thing covers only what lies in its box. And what stands in it altogether is not covered by it but in a room: the walls behind a sofa's back are nearer than AROUND times the size of its patches (WL158B).
// surface: the one that the point is on
constexpr real AROUND = 2;
FN bool in_box(const real *into, vec p) {
    const vec y = carry(into, p);
    return most(most(real(fabs(y.x)), real(fabs(y.y))), real(fabs(y.z))) <= 1;
}
FN bool stands_in(const real *inner, const real *outer) {              // whether the box of the one lies in that of the other
    const vec a = at(inner), b = at(inner + 4), c = at(inner + 8);      // (the rows: at right angles, each as long as one half extent goes into one)
    const vec u = (1 / dot(a, a)) * a, v = (1 / dot(b, b)) * b, w = (1 / dot(c, c)) * c;
    const vec middle = real(-1) * (inner[3] * u + inner[7] * v + inner[11] * w);
    for (int k = 0; k < 8; ++k)
        if (!in_box(outer, middle + real(k & 1 ? 1 : -1) * u + real(k & 2 ? 1 : -1) * v + real(k & 4 ? 1 : -1) * w)) return false;
    return true;
}
FN bool can_hold(const Shapes &B, int surface, int place, vec from) { return in_box(B.into + 12 * place, from) && !stands_in(B.into + 12 * surface, B.into + 12 * place); }
FN void beside(vec up, vec &x, vec &y) {                                // two directions at right angles to a third one and to each other
    const real s = copysign(1_r, up.z), a = -1 / (s + up.z), b = up.x * up.y * a;
    x = {1 + s * up.x * up.x * a, s * b, -s * up.x}, y = {b, s + up.y * up.y * a, -up.y};
}
// Whether a point lies in a slab, though the ray along its normal goes a long way through it: the foot of a pillar that reaches into the floor's slab. A closed mesh that a ray meets first from within holds the ray's begin, whichever way the ray
// goes. That it is met so on both sides, each before the way is AROUND times the size of the patch long, tells the slab from the shell of a room
FN bool sunk(const Bodies &w, const Shapes &B, int surface, vec from, vec up, real size) {
    bool can = false;
    for (int b = 0; b < B.count && !can; ++b) can = B.kind[b] == MESH && B.surface[b] != surface && in_box(B.into + 12 * b, from);
    if (!can) return false;                                             // (nearly every point: no ray is asked for it)
    vec d[2];
    beside(up, d[0], d[1]);
    for (int k = 0; k < 2; ++k) {
        const Hit hit = nearest(B.meshes, from, d[k], 0, AROUND * size);
        if (!from_within(w, hit)) continue;
        const int thing = w.owner[hit.prim], place = w.place[thing];
        if (!w.closed[thing] || place < 0 || place == surface || !can_hold(B, surface, place, from)) continue;
        const Hit other = nearest(B.meshes, from, real(-1) * d[k], 0, AROUND * size);
        if (from_within(w, other) && w.owner[other.prim] == thing) return true;
    }
    return false;
}
FN bool enclosed(const Bodies &w, const Shapes &B, int surface, vec from, vec up, real size, const Hit &first) {
    vec x, y;
    beside(up, x, y);
    const long long meshes = B.meshes;
    const int thing = w.owner[first.prim], place = w.place[thing];
    if (place >= 0 && place != surface && !can_hold(B, surface, place, from)) return false;
    for (int k = 0; k < 16; ++k) {
        const real tilt = k < 8 ? .6108652_r : 1.0471976_r, turn = PI / 4 * (k % 8 + (k < 8 ? 0 : .5_r));         // 35 and 60 degrees from the normal
        const vec d = real(cos(tilt)) * up + real(sin(tilt)) * (real(cos(turn)) * x + real(sin(turn)) * y);
        const Hit hit = nearest(meshes, from, d, 0, AROUND * size);
        if (from_within(w, hit)) continue;
        if (hit.prim < 0 || w.owner[hit.prim] == thing) return false;
        Hit next = hit;
        if (w.side[thing] == 0) next = nearest(meshes, from, d, hit.t * (1 - 1e-4_r), AROUND * size, 255, FROM_BEHIND);
        else for (int step = 0; step < 3 && next.prim >= 0 && w.owner[next.prim] != thing; ++step)          // (its triangles go the other way round: it is met from the same side as the floor, one after the other)
            next = nearest(meshes, from, d, next.t * (1 + 1e-4_r), AROUND * size, 255, FROM_FRONT);
        if (next.prim < 0 || w.owner[next.prim] != thing) return false;
    }
    return true;
}

// The covered points of a grid x grid of cell midpoints (u index first) on each of these patches: found, and their number. code, exposed: null, or
// Exposure.code and .e of an earlier state; ``other`` then says whether a patch's points are others than in it
KERNEL cover(unsigned n, Charts C, Shapes B, const int *patches, int grid, bool *found, int *count, const int *code, const bool *exposed, int *other, Bodies bodies) {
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
    for (int b = 0; b < B.count && !hit; ++b)
        if (B.kind[b] != MESH && B.surface[b] != s)                     // a convex or flat surface covers nothing of itself
            hit = meets(B.kind[b], carry(B.into + 12 * b, from), turn(B.into + 12 * b, way), 0, 1);
    if (!hit && B.meshes) {
        const Hit first = nearest(B.meshes, from, way, 0, bodies.side ? most(AROUND / C.reach, 1_r) : 1_r);
        hit = first.prim >= 0 && (first.t < 1 || (from_within(bodies, first) && enclosed(bodies, B, s, from, (1 / C.size[p]) * up, C.size[p], first)));
        if (!hit && bodies.closed) hit = sunk(bodies, B, s, from, (1 / C.size[p]) * up, C.size[p]);
    }
    found[lane] = hit;
    if (hit) atomicAdd(count + k, 1);
    if (code && hit != (code[p] == -2 || (code[p] >= 0 && !exposed[size_t(code[p]) * grid * grid + cell]))) other[k] = 1;
}

// ---------------------------------------------------------------------------------------------------- what the exposed points make of the hats
struct Grid {
    const bool *e;                      // [rows, G, G]: the exposed points of the patches with a covered part
    const int *patch;                   // [rows]: which patches these are
    const float *density;               // [patches of the carrier, G]: the chart's density along u (null: the same everywhere)
    int G;
};
FN float hat(int node, int size, float x) { return fmaxf(0.f, 1 - fabsf(x * (size - 1) - node)); }
// how many of the points from ``from`` on (``count`` of them, side by side) are exposed; four at a time where they lie that way
FN int open_points(const bool *e, int count) {
    int sum = 0, k = 0;
    if (!(size_t(e) & 3)) for (; k + 4 <= count; k += 4) sum += __popc(*(const unsigned *)(e + k));         // (a bool is 0 or 1)
    for (; k < count; ++k) sum += e[k];
    return sum;
}
// the points of an axis with K of them (their middles) from ``from`` up to ``to`` that lie under the hat of a node: narrows the range
FN void under(int node, int size, int K, int &from, int &to) {
    from = most(from, int(floorf(float(node - 1) / (size - 1) * K - .5f))), to = least(to, int(ceilf(float(node + 1) / (size - 1) * K + .5f)));
}

// Exposure.spread: the mean of every hat over the exposed part of every cell. out [rows, nodes^2, cells]; the cells are those of the levels from ``level`` on, level after level (i, then j,
// i along u), and those of a level are asked with ``max(2, G / 2^level)`` points an axis. A cell without exposed area: the mean over the whole cell. (Lanes side by side are at one cell: the cells of a
// coarse level have more points.) some: the rows that are asked
KERNEL spread(unsigned n, Grid g, const int *some, int level, int cells, int nodes, float *out) {
    LANE(n);
    const int N = nodes * nodes, node = lane % N, c = lane / N % cells, k0 = lane / N / cells, row = some[k0], a = node / nodes, b = node % nodes;
    float &to = out[(size_t(k0) * N + node) * cells + c];
    int l = level, k = c;
    while (k >= 1 << 2 * l) k -= 1 << 2 * l, ++l;
    const int m = 1 << l, sub = most(2, (g.G + m - 1) / m), K = m * sub, i0 = k / m * sub, j0 = k % m * sub;
    const bool *e = g.e + size_t(row) * g.G * g.G;
    const float *d = g.density ? g.density + size_t(g.patch[row]) * g.G : nullptr;
    const auto at = [&](int x) { return least(int((x + .5f) / K * g.G), g.G - 1); };       // the nearest sample of the exposure
    float total = 0, sum = 0;
    for (int i = i0; i < i0 + sub; ++i) {
        const float w = d ? d[at(i)] : 1;
        int count = 0;
        if (K == g.G) count = open_points(e + i * K + j0, sub);
        else for (int j = j0; j < j0 + sub; ++j) count += e[at(i) * g.G + at(j)];
        total += w * count;
    }
    int from_i = i0, to_i = i0 + sub, from_j = j0, to_j = j0 + sub;
    under(a, nodes, K, from_i, to_i), under(b, nodes, K, from_j, to_j);
    if (total > 0) {
        for (int i = from_i; i < to_i; ++i) {
            float part = 0;
            for (int j = from_j; j < to_j; ++j) if (e[at(i) * g.G + at(j)]) part += hat(b, nodes, (j + .5f) / K);
            sum += (d ? d[at(i)] : 1) * hat(a, nodes, (i + .5f) / K) * part;
        }
        to = sum / total;
        return;
    }
    float along = 0, across = 0, plain = 0, weight = 0;                 // the hats' means over the whole cell: along u by the density, along v
    for (int i = i0; i < i0 + sub; ++i) along += (d ? d[at(i)] : 1) * hat(a, nodes, (i + .5f) / K), plain += hat(a, nodes, (i + .5f) / K), weight += d ? d[at(i)] : 1;
    for (int j = j0; j < j0 + sub; ++j) across += hat(b, nodes, (j + .5f) / K);
    to = (weight > 0 ? along / weight : plain / sub) * (across / sub);
}

// Exposure.operator: out [rows, S^2, S^2], what ``normalise`` does to the nodes of a patch as a matrix. plain [S^2, s_in^2]: material_readout.plain_weights. A block a patch: the exposed and the whole
// volumes of the incident hats; the shares of the outgoing ones (Exposure.pushed); then the nodes that have less than ``floor`` take the values of those around them, growing from the ones
// that have more, by their exposed volumes. Launched with as many blocks as rows are asked (some)
KERNEL operators(unsigned n, Grid g, const int *some, const float *plain, int s_in, int S, float floor, float *out) {
#ifndef RAYS
    enum { NODES = 49 };
    __shared__ float exposed[NODES], whole[NODES], den[2][NODES], num[2][NODES * NODES];
    const int lane = threadIdx.x, all = blockDim.x, row = some[blockIdx.x], G = g.G, N = S * S;
    const bool *e = g.e + size_t(row) * G * G;
    const float *d = g.density ? g.density + size_t(g.patch[row]) * G : nullptr;
    const auto axis = [&](int k) { return (k == 0 || k == S - 1 ? .5f : 1.f) / (S - 1); };
    if (lane < s_in * s_in) {
        const int a = lane / s_in, b = lane % s_in;
        int from_i = 0, to_i = G, from_j = 0, to_j = G;
        under(a, s_in, G, from_i, to_i), under(b, s_in, G, from_j, to_j);
        float open = 0, along = 0, across = 0;
        for (int i = from_i; i < to_i; ++i) {
            const float w = (d ? d[i] : 1) * hat(a, s_in, (i + .5f) / G);
            float part = 0;
            for (int j = from_j; j < to_j; ++j) if (e[i * G + j]) part += hat(b, s_in, (j + .5f) / G);
            open += w * part, along += w;
        }
        for (int j = from_j; j < to_j; ++j) across += hat(b, s_in, (j + .5f) / G);
        exposed[lane] = open, whole[lane] = along * across;
    }
    __syncthreads();
    if (lane < N) {
        float top = 0, bottom = 0;
        for (int k = 0; k < s_in * s_in; ++k) top += plain[lane * s_in * s_in + k] * exposed[k], bottom += plain[lane * s_in * s_in + k] * whole[k];
        const float share = bottom > 0 ? top / bottom : 0, live = share >= floor ? 1.f : 0.f;
        den[0][lane] = share * (axis(lane / S) * axis(lane % S)) * live;
        for (int k = 0; k < N; ++k) num[0][lane * N + k] = k == lane ? live : 0.f;
    }
    __syncthreads();
    int now = 0;
    for (int step = 0; step < S - 1; ++step, now = 1 - now) {
        for (int x = lane; x < N * (N + 1); x += all) {                  // (a node's row of num, and its den as one more column)
            const int r = x / (N + 1), k = x % (N + 1);
            float sum = 0;
            if (!(den[now][r] > 0)) {
                for (int i = most(r / S - 1, 0); i <= least(r / S + 1, S - 1); ++i) for (int j = most(r % S - 1, 0); j <= least(r % S + 1, S - 1); ++j)
                    if (i * S + j != r) sum += k < N ? num[now][(i * S + j) * N + k] : den[now][i * S + j];
            } else sum = k < N ? num[now][r * N + k] : den[now][r];
            if (k < N) num[1 - now][r * N + k] = sum; else den[1 - now][r] = sum;
        }
        __syncthreads();
    }
    for (int x = lane; x < N * N; x += all) out[size_t(blockIdx.x) * N * N + x] = den[now][x / N] > 0 ? num[now][x] / den[now][x / N] * (axis(x / N / S) * axis(x / N % S)) : 0.f;
#endif
}

// Values at the nodes of patches by the matrices [.., S^2, S^2] of these: jobs [.., 2]: the row of the values, and that of the matrix; values [.., numbers, S^2, 3]; out [jobs, numbers, S^2, 3]. And the
// way back into the values. A lane a job, number and node. (In place, a lane a job and number, one launch in place of two took six times as long: a few thousand lanes, each of which waits for its memory over and over)
KERNEL normalised(unsigned n, const int *jobs, const float *matrix, int numbers, int N, const float *values, float *out) {
    LANE(n);
    const int job = lane / (numbers * N), number = lane / N % numbers, node = lane % N;
    const float *m = matrix + (size_t(jobs[2 * job + 1]) * N + node) * N, *x = values + (size_t(jobs[2 * job]) * numbers + number) * N * 3;
    float sum[3] = {0, 0, 0};
    for (int k = 0; k < N; ++k) if (m[k] != 0) take(sum, m[k], x + 3 * k);
    for (int c = 0; c < 3; ++c) out[size_t(lane) * 3 + c] = sum[c];
}
KERNEL put_back(unsigned n, const int *jobs, int size, const float *from, float *values) {
    LANE(n);
    values[size_t(jobs[2 * (lane / size)]) * size + lane % size] = from[lane];
}
