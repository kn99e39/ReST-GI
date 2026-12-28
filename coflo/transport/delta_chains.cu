// The light that arrives through delta events, as maps on the patches and as a part of a state. See delta_chains.py.
//
// A patch has grids of 2^l x 2^l cells from COARSEST to its own finest level, which is as fine as its arrivals allow. The nodes of all its
// grids lie one after the other in a buffer, the coarsest first, those of the next patch behind them; the cells (from one cell on) in
// another. A patch's grids are made by one block of lanes, level after level (``pyramid``).
//
// The last part of the file is the pass that makes the arrivals on a scene that kernels can trace (coflo.physical.scene_kernel): ``walk`` and ``pilot``,
// launched with rays (coflo.physical.ray_kernel), and ``settle``, which gives the arrivals their address on the carrier; and what an edit asks of the arrivals
// that were found past the shapes that stand (coflo.transport.standing_chains): ``review``, ``renew``, ``join`` and ``record``.
#include "../physical/scene_kernel.cuh"
#include "../physical/movers.cuh"
#include "../geometry/mesh_address.cuh"

constexpr int COARSEST = 2, FINEST = 7;                 // delta_chains.COARSEST, FINEST
constexpr long long NOBODY = 0x7fffffffffffffff;        // a cell without an arrival (delta_chains.NOBODY)

FN int nodes_below(int level) { return ((1 << 2 * level) - 16) / 3 + 2 * ((1 << level) - 4) + level - COARSEST; }     // of a patch's grids that are coarser
FN int cells_below(int level) { return ((1 << 2 * level) - 1) / 3; }
FN int axes_below(int level) { return (1 << level) - 4 + level - COARSEST; }                                         // nodes along one axis
constexpr int LEVELS = FINEST - COARSEST + 1, AXES = 258;                                                          // .. of all levels

struct Arrivals {                           // what every start point brought
    int NP;                                 // the number of patches; as the patch of an arrival: it came nowhere
    const int *patch, *bin, *events;
    const float *u, *v, *zz, *pp;           // where on the patch, and where in its bin the direction lies
    const float *wx, *wy, *wz;              // the direction it came from
    const float *red, *green, *blue;        // flux
    const int *at;                          // the number of the start point (null: that of the row)
    const int *gone;                        // of the first ``stood`` rows: the build that took the arrival away last (null: none was)
    int stood, now;                         // now: this build
};

struct Maps {
    const int *level;                       // the finest level of a patch, -1 where nothing arrives
    const int *ends;                        // [2, NP]: where its nodes end, and its cells; the finest grid is the last
    int NP, picks;                          // picks: directions of a cell
    float *sums;                            // [nodes, 4]: under every hat, the flux and the squares of what the arrivals bring
    float *detail;                          // [nodes, 4]: what a grid shows beyond the next coarser one, and its variance
    float *light;                           // [nodes, 3]: irradiance
    long long *won;                         // [cells, picks]: the arrival that gives the direction (low half) and the number it won with
    float *way;                             // [cells, picks, 3]: that direction
};

struct Charts {                             // of the patches, whatever their pose
    const float *along;                     // [NP, AXES]: 1 / area behind a node along u (along v it is 2^level, twice that at the ends)
    const float *edge;                      // [NP, LEVELS, 2]: how far the line through the outer two nodes is continued, at u = 0 and 1
};

struct Records { int *patch, *bin, *events; float *place, *flux; };         // the arrivals that are kept: place [n, 4], flux [n, 3]

FN int first_node(const Maps &m, int p, int level) { return m.ends[p] - nodes_below(m.level[p] + 1) + nodes_below(level); }
FN int first_cell(const Maps &m, int p, int level) { return m.ends[m.NP + p] - cells_below(m.level[p] + 1) + cells_below(level); }

FN float uniform(unsigned x, unsigned y) {              // in (0, 1], a number for every pair (pcg2d: Jarzynski and Olano 2020)
    x = x * 1664525u + 1013904223u; y = y * 1664525u + 1013904223u;
    x += y * 1664525u; y += x * 1664525u;
    x ^= x >> 16; y ^= y >> 16;
    x += y * 1664525u; y += x * 1664525u;
    return ((x ^ x >> 16) >> 8) * 0x1p-24f + 0x1p-24f;
}

// ---------------------------------------------------------------------------------------------------- start points
// the patch of every start point: first [patches] holds the number of each patch's first one
KERNEL owners(unsigned n, const int *first, int patches, int *row) {
    LANE(n);
    int low = 0, high = patches;
    while (high - low > 1) {
        const int k = (low + high) / 2;
        if (first[k] <= int(lane)) low = k; else high = k;
    }
    row[lane] = low;
}

// ---------------------------------------------------------------------------------------------------- the grids
KERNEL tally(unsigned n, const int *patch, int NP, int *count) {
    LANE(n);
    if (patch[lane] < NP) atomicAdd(count + patch[lane], 1);
}

// the finest level of every patch, with per_node arrivals a cell, and the sizes of its grids [2, NP]: nodes, cells. some: the patches that get grids (null: all)
KERNEL levels(unsigned n, const int *count, const bool *some, int per_node, int *level, int *sizes) {
    LANE(n);
    int l = COARSEST;
    while (l < FINEST && count[lane] >= per_node << 2 * (l + 1)) ++l;
    const bool any = count[lane] > 0 && !(some && !some[lane]);
    level[lane] = any ? l : -1;
    sizes[lane] = any ? nodes_below(l + 1) : 0;
    sizes[n + lane] = any ? cells_below(l + 1) : 0;
}

// what a reader needs of a patch [4, NP]: whether there is a map, the first node and the first cell of its finest grid, the cells along an axis; and its level.
// Where some are given, the others keep what ``before`` says of them (.. and ``level_before``), and the grids of these lie behind ``nodes`` nodes and ``cells`` cells.
KERNEL guide(unsigned n, Maps m, const bool *some, const int *before, const int *level_before, int nodes, int cells, int *out, int *level) {
    LANE(n);
    if (some && !some[lane]) {
        for (int k = 0; k < 4; ++k) out[k * n + lane] = before[k * n + lane];
        level[lane] = level_before[lane];
        return;
    }
    const int l = m.level[lane];
    out[lane] = l >= 0;
    out[n + lane] = l < 0 ? 0 : nodes + first_node(m, lane, l);
    out[2 * n + lane] = l < 0 ? 0 : cells + first_cell(m, lane, l);
    out[3 * n + lane] = l < 0 ? 1 : 1 << l;
    level[lane] = l;
}

// every arrival on a patch that gets grids: onto the finest one, onto the S x S nodes of an incident state (onto [2, NP, S^2, 3]: through one event, through
// more; a caustic brings a node some hundred thousand arrivals, and the sum in double precision keeps the digits of each), and as a candidate for the direction of its cell
KERNEL lay(unsigned n, Arrivals a, Maps m, int S, int seed, double *onto) {
    LANE(n);
    const int p = a.patch[lane];
    if (p >= a.NP || m.level[p] < 0 || (int(lane) < a.stood && a.gone[lane] == a.now)) return;
    const float f[3] = {a.red[lane], a.green[lane], a.blue[lane]}, mean = (f[0] + f[1] + f[2]) / 3;
    const float u = between(a.u[lane], 0.f, 1.f), v = between(a.v[lane], 0.f, 1.f);
    const int level = m.level[p], side = 1 << level, at = a.at ? a.at[lane] : int(lane);
    const Between i(u * side, side + 1), j(v * side, side + 1), x(u * (S - 1), S), y(v * (S - 1), S);
    float *grid = m.sums + size_t(first_node(m, p, level)) * 4;
    double *state = onto + (size_t(a.events[lane] > 1) * a.NP + p) * (S * S) * 3;
    for (int k = 0; k < 4; ++k) {
        const float w = i.weight(k >> 1) * j.weight(k & 1), h = x.weight(k >> 1) * y.weight(k & 1);
        float *to = grid + ((i.k + (k >> 1)) * (side + 1) + j.k + (k & 1)) * 4;
        double *in = state + ((x.k + (k >> 1)) * S + y.k + (k & 1)) * 3;
        give(to, w, f);
        atomicAdd(to + 3, mean * w * (mean * w));
        for (int c = 0; c < 3; ++c) atomicAdd(in + c, double(h) * f[c]);
    }
    if (!(mean > 0)) return;
    // each of the ``picks`` groups of arrivals has one winner a cell: the smallest number, drawn so that everyone wins in proportion to its flux
    const float number = -logf(uniform(at, seed)) / mean;
    atomicMin(m.won + size_t(first_cell(m, p, level) + i.k * side + j.k) * m.picks + at % m.picks, (long long)(__float_as_int(number)) << 32 | lane);
}

// ---------------------------------------------------------------------------------------------------- irradiance
// the sums of a level from those of the next finer one: a hat is a sum of finer hats. (The squares of its weights are not; the same rule comes
// close, and is exact for arrivals at the nodes.)
FN void coarser(const Maps &m, int p, int level, int node) {
    const int side = (1 << level) + 1, i = node / side, j = node % side;
    const int finer = 2 * side - 1;
    const float *from = m.sums + size_t(first_node(m, p, level + 1)) * 4;
    float sum[4] = {0, 0, 0, 0};
    for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b) {
        const int k = 2 * i + a, l = 2 * j + b;
        if (k < 0 || l < 0 || k >= finer || l >= finer) continue;
        const float w = (a ? .5f : 1.f) * (b ? .5f : 1.f);
        for (int c = 0; c < 4; ++c) sum[c] += w * from[(k * finer + l) * 4 + c];
    }
    for (int c = 0; c < 4; ++c) m.sums[size_t(first_node(m, p, level) + node) * 4 + c] = sum[c];
}

// The irradiance that a grid alone gives at a node: the flux under its hat by the area behind it; and its variance. The hat of a node on the
// patch's edge covers one side of the node only, so its mean stands for a point inside the patch (its centroid, a third of a cell in). The
// value at the edge itself is the line through the two outer nodes, continued; without it neighbouring patches meet in a step wherever the
// irradiance has a slope.
FN void estimate(const Maps &m, const Charts &c, int p, int level, int i, int j, float *out) {
    const int last = 1 << level, di = i == 0 ? 1 : i == last ? -1 : 0, dj = j == 0 ? 1 : j == last ? -1 : 0;
    const float *sums = m.sums + size_t(first_node(m, p, level)) * 4, *along = c.along + size_t(p) * AXES + axes_below(level);
    const float fi = di ? c.edge[(p * LEVELS + level - COARSEST) * 2 + (i == last)] : 0, fj = dj ? .5f : 0;
    for (int k = 0; k < 4; ++k) out[k] = 0;
    for (int a = 0; a <= (di != 0); ++a) for (int b = 0; b <= (dj != 0); ++b) {
        const int k = i + a * di, l = j + b * dj;
        const float w = (a ? -fi : 1 + fi) * (b ? -fj : 1 + fj) * along[k] * (l == 0 || l == last ? 2 * last : last);
        const float *from = sums + (k * (last + 1) + l) * 4;
        take(out, w, from);
        out[3] += w * w * from[3];
    }
}

// a level's own irradiance: on the coarsest grid as it is; on a finer one as the interpolated irradiance of the coarser grid (which is
// finished) and the difference from it
FN void refine(const Maps &m, const Charts &c, int p, int level, int node) {
    const int side = (1 << level) + 1, i = node / side, j = node % side;
    float own[4];
    estimate(m, c, p, level, i, j, own);
    const size_t at = first_node(m, p, level) + node;
    if (level == COARSEST) {
        for (int k = 0; k < 3; ++k) m.light[at * 3 + k] = m.level[p] == level ? most(own[k], 0.f) : own[k];
        return;
    }
    const int half = (side + 1) / 2, a = i & 1, b = j & 1;
    const float *below = m.light + size_t(first_node(m, p, level - 1) + (i / 2) * half + j / 2) * 3;
    for (int k = 0; k < 3; ++k) {
        const float base = .25f * (below[k] + below[(a * half) * 3 + k] + below[b * 3 + k] + below[(a * half + b) * 3 + k]);
        m.light[at * 3 + k] = base;
        m.detail[at * 4 + k] = own[k] - base;
    }
    m.detail[at * 4 + 3] = own[3];
}

// The difference is kept with the weight 1 - (threshold x sigma)^2 / difference^2, not below 0, both squares averaged over the 3 x 3 nodes
// around: what does not stand out of the noise of the arrivals is left out.
FN void keep(const Maps &m, int p, int level, int node, float threshold) {
    const int side = (1 << level) + 1, i = node / side, j = node % side;
    const size_t first = first_node(m, p, level);
    float noise = 0, signal = 0;
    for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b) {
        const float *d = m.detail + (first + between(i + a, 0, side - 1) * side + between(j + b, 0, side - 1)) * 4;
        const float mean = (d[0] + d[1] + d[2]) / 3;
        noise += d[3] / 9;
        signal += mean * mean / 9;
    }
    const float w = between(1 - threshold * threshold * noise / most(signal, 1e-30f), 0.f, 1.f);
    for (int k = 0; k < 3; ++k) {
        const float x = m.light[(first + node) * 3 + k] + w * m.detail[(first + node) * 4 + k];
        m.light[(first + node) * 3 + k] = m.level[p] == level ? most(x, 0.f) : x;
    }
}

// ---------------------------------------------------------------------------------------------------- directions
// the winners of a level's cells: the best of the four cells in each
FN void winners(const Maps &m, int p, int level, int one) {
    const int side = 1 << level, group = one % m.picks, cell = one / m.picks, i = cell / side, j = cell % side;
    const long long *from = m.won + size_t(first_cell(m, p, level + 1) + 2 * i * (2 * side) + 2 * j) * m.picks + group;
    long long best = NOBODY;
    for (int k = 0; k < 4; ++k) best = least(best, from[((k >> 1) * (2 * side) + (k & 1)) * m.picks]);
    m.won[size_t(first_cell(m, p, level) + cell) * m.picks + group] = best;
}

// the directions of the cells of a patch's finest level: the group's winner, else the best of the other groups in the cell, else what the next coarser cell has
FN void directions(const Arrivals &a, const Maps &m, int p, int level, int one) {
    const int side = 1 << level, group = one % m.picks, cell = one / m.picks, i = cell / side, j = cell % side;
    long long best = NOBODY;
    for (int l = level; l >= 0 && best == NOBODY; --l) {
        const long long *won = m.won + size_t(first_cell(m, p, l) + ((i >> (level - l)) << l) + (j >> (level - l))) * m.picks;
        best = won[group];
        if (best == NOBODY) for (int k = 0; k < m.picks; ++k) best = least(best, won[k]);
    }
    const unsigned from = unsigned(best & 0xffffffff);
    float *way = m.way + (size_t(first_cell(m, p, level) + cell) * m.picks + group) * 3;
    way[0] = best == NOBODY ? 0 : a.wx[from];
    way[1] = best == NOBODY ? 0 : a.wy[from];
    way[2] = best == NOBODY ? 1 : a.wz[from];
}

// All of that for one patch by one block of lanes, from the sums on its finest grid and the winners of its finest cells: a level waits for the one before it.
// Launched with as many blocks as there are patches.
KERNEL pyramid(unsigned n, Arrivals a, Maps m, Charts c, float threshold) {
#ifndef RAYS
    const int p = blockIdx.x, mine = threadIdx.x, all = blockDim.x, top = m.level[p];
    if (top < 0) return;
    const auto nodes = [](int level) { return ((1 << level) + 1) * ((1 << level) + 1); };
    for (int level = top - 1; level >= COARSEST; --level) {
        for (int k = mine; k < nodes(level); k += all) coarser(m, p, level, k);
        __syncthreads();
    }
    for (int level = COARSEST; level <= top; ++level) {
        for (int k = mine; k < nodes(level); k += all) refine(m, c, p, level, k);
        __syncthreads();
        if (level == COARSEST) continue;
        for (int k = mine; k < nodes(level); k += all) keep(m, p, level, k, threshold);
        __syncthreads();
    }
    for (int level = top - 1; level >= 0; --level) {
        for (int k = mine; k < (m.picks << 2 * level); k += all) winners(m, p, level, k);
        __syncthreads();
    }
    for (int k = mine; k < (m.picks << 2 * top); k += all) directions(a, m, p, top, k);
#endif
}

// ---------------------------------------------------------------------------------------------------- states
// every step-th start point's arrival, for as many
KERNEL thin(unsigned n, Arrivals a, int step, Records r) {
    LANE(n);
    const unsigned k = lane * step;
    r.patch[lane] = a.patch[k];
    if (a.patch[k] >= a.NP) return;
    r.bin[lane] = a.bin[k];
    r.events[lane] = a.events[k];
    float *q = r.place + size_t(lane) * 4, *f = r.flux + size_t(lane) * 3;
    q[0] = a.u[k]; q[1] = a.v[k]; q[2] = a.zz[k]; q[3] = a.pp[k];
    f[0] = step * a.red[k]; f[1] = step * a.green[k]; f[2] = step * a.blue[k];
}

// Start points that are even in area on the chain patches, from the triangles that the patches consist of (DeltaChains._pieces): u picks the triangle of the
// patch by its share of the area, and what is left of u, with v, the place in it. Point and normal in the world.
struct Pieces {
    const int *first, *last, *surface;      // of a chain patch: its first and its last triangle, its surface
    const float *end;                       // of a triangle: where its share of the patch's area ends, from 0 to 1 along the triangles of the patch
    const float *corners, *normal;          // [triangles, 3, 3], [triangles, 3], in the rest frames
    const float *pose;                      // [surfaces, 3, 4]: from the rest frames to the world
};
FN void on_pieces(const Pieces &t, int r, float u, float v, float *point, float *normal) {
    int lo = t.first[r], hi = t.last[r];
    const float at = between(u, 0.f, 1.f);
    for (int step = 0; lo < hi && step < 32; ++step) {                  // the first triangle whose share ends beyond u
        const int mid = (lo + hi) >> 1;
        if (t.end[mid] > at) hi = mid; else lo = mid + 1;
    }
    const float begin = lo > t.first[r] ? t.end[lo - 1] : 0.f, share = sqrt(between((at - begin) / most(t.end[lo] - begin, 1e-30f), 0.f, 1.f)), w = between(v, 0.f, 1.f);
    const float *c = t.corners + size_t(lo) * 9, *m = t.pose + size_t(t.surface[r]) * 12, *g = t.normal + size_t(lo) * 3, k[3] = {1 - share, w * share, (1 - w) * share};
    float x[3];
    for (int a = 0; a < 3; ++a) x[a] = k[0] * c[a] + k[1] * c[3 + a] + k[2] * c[6 + a];
    for (int a = 0; a < 3; ++a) {
        point[a] = m[4 * a] * x[0] + m[4 * a + 1] * x[1] + m[4 * a + 2] * x[2] + m[4 * a + 3];
        normal[a] = m[4 * a] * g[0] + m[4 * a + 1] * g[1] + m[4 * a + 2] * g[2];
    }
}
KERNEL starts(unsigned n, Pieces t, const int *row, const float *u, const float *v, float *point, float *normal) {
    LANE(n);
    on_pieces(t, row[lane], u[lane], v[lane], point + size_t(lane) * 3, normal + size_t(lane) * 3);
}

// The records onto the patches of a split incident state that are not flat. row: of a flat patch a number from 0 on, -1 - k for the k-th of the others: first
// ``wholes`` full ones, values [.., NB, S^2, A^2, 3], then lobed ones, whose light goes to apart [.., NB, A^2, S^2, 3], row lands[k - wholes] (-1: left out).
// events: of the longest chain that counts; only [NP]: the patches that count (null: all). values null: the full ones are left out (a second call for other lobed ones).
KERNEL project(unsigned n, Records r, int NP, int NB, int S, int A, int events, const bool *only, const int *row, int wholes, float *values, const int *lands, float *apart) {
    LANE(n);
    const int p = r.patch[lane];
    if (p >= NP || r.events[lane] > events || row[p] >= 0 || (only && !only[p])) return;
    const int other = -1 - row[p], land = other < wholes ? -1 : lands ? lands[other - wholes] : -1;
    if (land < 0 && (other >= wholes || !values)) return;
    const int along = land < 0 ? A * A : 1, across = land < 0 ? 1 : S * S;                      // one node, one direction further
    const float *q = r.place + size_t(lane) * 4, *f = r.flux + size_t(lane) * 3;
    const Between u(between(q[0], 0.f, 1.f) * (S - 1), S), v(between(q[1], 0.f, 1.f) * (S - 1), S), z(between(q[2], 0.f, 1.f) * (A - 1), A), t(between(q[3], 0.f, 1.f) * (A - 1), A);
    float *cell = (land < 0 ? values + size_t(other) * NB * (S * S * A * A) * 3 : apart + size_t(land) * NB * (S * S * A * A) * 3) + size_t(r.bin[lane]) * (S * S * A * A) * 3;
    for (int k = 0; k < 4; ++k) for (int l = 0; l < 4; ++l)
        give(cell + (((u.k + (k >> 1)) * S + v.k + (k & 1)) * along + ((z.k + (l >> 1)) * A + t.k + (l & 1)) * across) * 3,
             u.weight(k >> 1) * v.weight(k & 1) * z.weight(l >> 1) * t.weight(l & 1), f);
}

// ---------------------------------------------------------------------------------------------------- the pass on a scene of kernels
// The pass that makes the arrivals (DeltaChains._pass) on a scene that kernels can trace (coflo.physical.scene_kernel; its conventions: scene_kernel.cuh). A start
// point on a chain patch takes the light of the sources by one direction drawn towards them, and the scene's own materials carry it on from chain surface to chain
// surface, in the direction of the light's travel, to the first surface off the chain. The start points are those of the recorded pass (the same numbers); the
// directions towards the emitters and the events after the first are drawn by other maps and numbers than Mitsuba's, with the same densities.
constexpr float PROBE = 1e-3f;              // delta_chains.PROBE

struct Walk {
    const int *first;                       // [patches]: the number of a chain patch's first start point
    const float *area;                      // [patches]: the area that one of its start points stands for
    const int *rows;                        // [patches]: which chain patches these are (null: all, in their order); what follows is by the chain patch
    const int *surface;                     // its surface of the carrier
    const int *step, *shift;                // the numbers of a start point (DeltaChains._numbers): [dims] steps and [patches, dims] shifts, 32 bits each
    const bool *chain;                      // [surfaces of the carrier]: the chain surfaces
    const float *point, *normal, *density;  // start points that are given lane by lane ([n, 3] each; null: from the pieces), and the chart's density there (null: 1)
    const int *list;                        // the numbers of the launch's start points (null: from ``offset`` on)
    int patches, dims;
    int offset;                             // the number of the launch's first start point
    int events;                             // of the longest chain
    int kinds;                              // the shapes that the rays ask (tracer::ALL; STANDING: as if those that move were away)
    unsigned seed;
};

struct Ways {                               // the ways of the light, from the source to a start point and from there from event to event to the arrival: what a shape that moves can get into
    int *used;                              // [1]: how many there are; those beyond ``room`` are not here
    float *start;                           // [room, 4]: a point, and how far it goes
    float *along;                           // [room, 4]: the direction (unit), and the bits of the start point's number
    int room;                               // 0: none is kept
};
FN void note(const Ways &ways, vec from, vec along, real far, unsigned at) {
    if (!ways.room) return;
    const int k = atomicAdd(ways.used, 1);
    if (k >= ways.room) return;
    float *a = ways.start + size_t(k) * 4, *b = ways.along + size_t(k) * 4;
    a[0] = float(from.x), a[1] = float(from.y), a[2] = float(from.z), a[3] = float(far);
    b[0] = float(along.x), b[1] = float(along.y), b[2] = float(along.z), b[3] = __int_as_float(int(at));
}

struct Ends {                               // the arrays of Arrivals, to write
    int NP;
    int *patch, *bin, *events;
    float *u, *v, *zz, *pp, *wx, *wy, *wz, *red, *green, *blue;
    int *left;                              // [1]: the arrivals that ``settle`` leaves without an address
    int *at;                                // the number of the start point (null: nobody asks)
};

// The number that chose an emitter, as a number of [0, 1) once more, within that emitter's share: Mitsuba's scene.sample_emitter_direction draws the point on the
// emitter with it, so that two numbers a point are enough, and their strata stay whole in a scene of one emitter.
FN real again(const Scene &scene, real pick) {
    for (int k = 0; k < scene.lights && k < 4096; ++k) {
        const real chance = scene.glow[size_t(k) * tracer::G_COLUMNS + tracer::G_CHANCE];
        if (pick < chance || k == scene.lights - 1) return chance > 0 ? between(pick / chance, 0_r, real(.99999994)) : pick;
        pick -= chance;
    }
    return pick;
}

// A start point of the chain patch ``row``, the index-th of that patch: its numbers x [dims]; the scene's surface there, seen from the patch's side (a ray from just
// above the point has to meet the patch's own surface); and the light that arrives there straight from the sources, by one direction drawn towards them, shadow ray
// included. True where light arrives: flux [3] is then radiance / density x cosine x the chart's density, ``toward`` where it comes from, and ``far`` from how far.
FN bool begun(const Scene &scene, const Pieces &pieces, const Walk &w, unsigned lane, unsigned index, int row, float *x, tracer::Surface &y, vec &toward, real &far, float *flux) {
    using namespace tracer;
    for (int j = 0; j < w.dims; ++j) x[j] = fminf(float(index * unsigned(w.step[j]) + unsigned(w.shift[size_t(row) * w.dims + j])) * 0x1p-32f, 1 - 0x1p-24f);
    float p[3], n[3], density = 1;
    if (w.point) {
        for (int a = 0; a < 3; ++a) p[a] = w.point[size_t(lane) * 3 + a], n[a] = w.normal[size_t(lane) * 3 + a];
        if (w.density) density = w.density[lane];
    } else
        on_pieces(pieces, row, x[0], x[1], p, n);
    const vec normal = read3(n), down = -1 * normal;
    const Hit hit = nearest(scene.world, read3(p) + PROBE * normal, down, 0, 2 * PROBE, w.kinds);
    if (hit.prim < 0) return false;
    y = surface(scene, hit);
    if (y.light >= 0 || y.surface != w.surface[row]) return false;
    face(y, down);
    const Lit lit = towards(scene, y.p, x[2], again(scene, x[2]), x[3]);
    const real cosine = dot(y.ng, lit.d);
    if (!(lit.pdf > 0) || !(cosine > 0) || !reaches(scene, y, lit.d, lit.distance, w.kinds)) return false;      // (no ray is asked for light that comes from behind)
    const real scale = cosine * density / lit.pdf;
    for (int c = 0; c < 3; ++c) flux[c] = float(lit.L[c] * scale);
    toward = lit.d, far = lit.distance;
    return true;
}

// The record of a lane's arrival, before it has its address: the patch is -1, and the places of the address hold what an address is made from: ``bin`` the surface,
// ``pp`` the bits of its triangle's number, (u, v, zz) the point. The address is not asked here. It is arithmetic in double precision, a few arrivals among the lanes of
// a walk would each hold up the lanes beside them; a launch over the arrivals alone (``settle``) takes 1.4 ms for the 975,000 of 4.2 million lanes in the Dining Room.
FN void arrive(const Ends &out, unsigned lane, const tracer::Surface &y, vec toward, int events, const float *flux) {
    out.events[lane] = events;
    out.wx[lane] = float(toward.x), out.wy[lane] = float(toward.y), out.wz[lane] = float(toward.z);
    out.red[lane] = flux[0], out.green[lane] = flux[1], out.blue[lane] = flux[2];
    out.bin[lane] = y.surface, out.pp[lane] = __int_as_float(y.prim);
    out.u[lane] = float(y.p.x), out.v[lane] = float(y.p.y), out.zz[lane] = float(y.p.z);
    out.patch[lane] = -1;
}

// Every start point of a launch: its light, the chain of events, the arrival. A lane that arrives nowhere keeps the patch NP. The numbers of an event after the first
// are tracer::uniform of (start point, event), so that a pass in several launches is the pass in one, and one that is walked again takes the same way. ways: where the
// ways of the light are left.
KERNEL walk(unsigned n, Scene scene, Pieces pieces, Walk w, Ways ways, Ends out) {
    LANE(n);
    using namespace tracer;
    out.patch[lane] = out.NP;
    const unsigned at = w.list ? unsigned(w.list[lane]) : unsigned(w.offset) + lane;
    if (out.at) out.at[lane] = int(at);
    int one = 0, above = w.patches;
    while (above - one > 1) {                                           // the patch of the start point (``owners``)
        const int k = (one + above) / 2;
        if (w.first[k] <= int(at)) one = k; else above = k;
    }
    float x[7], flux[3];
    Surface y;
    vec toward;
    real far;
    if (!begun(scene, pieces, w, lane, at - unsigned(w.first[one]), w.rows ? w.rows[one] : one, x, y, toward, far, flux)) return;
    note(ways, y.p, toward, far, at);
    for (int c = 0; c < 3; ++c) flux[c] *= w.area[one];
    vec o = y.p, d = toward;
    int events = 0;
    for (int step = 0; step <= w.events; ++step) {
        if (step) {
            const Hit hit = nearest(scene.world, o, d, 0, FAR, w.kinds);
            note(ways, o, d, hit.prim < 0 ? FAR : hit.t, at);
            if (hit.prim < 0) return;
            y = surface(scene, hit);
            if (y.light >= 0) return;                                   // an emitter absorbs
            face(y, d);
            toward = -1 * d;
        }
        const vec wi = to_local(y, toward);
        if (!(wi.z > real(1e-6)) || y.surface < 0) return;
        if (!w.chain[y.surface]) {                                      // the first surface off the chain
            if (step) arrive(out, lane, y, toward, events, flux);
            return;
        }
        if (events >= w.events) return;
        const Scattered next = step ? sample(scene, y.material, y.u, y.v, wi, uniform(at, 3 * step, w.seed), uniform(at, 3 * step + 1, w.seed), uniform(at, 3 * step + 2, w.seed))
                                    : sample(scene, y.material, y.u, y.v, wi, x[4], x[5], x[6]);
        if (!(next.pdf > 0) || !(next.wo.z > real(1e-7))) return;
        d = to_world(y, next.wo), o = leave(y, d);
        for (int c = 0; c < 3; ++c) flux[c] *= next.weight[c];
        ++events;
        if (!(isfinite(flux[0]) && isfinite(flux[1]) && isfinite(flux[2])) || !(most(most(flux[0], flux[1]), flux[2]) > 0)) return;
    }
}

// The address of the arrivals of a walk, by the carrier's function for kernels (coflo.geometry.mesh_address: meshes with atlas charts, rectangles). rows: the records
// that wait for one, each once, in any order. What the function leaves to the carrier stays as it is and is counted.
KERNEL settle(unsigned n, MeshCharts charts, const long long *rows, Ends out) {
    LANE(n);
    const size_t at = rows[lane];
    if (out.patch[at] != -1) return;
    atlas::Address a;
    if (!atlas::located(charts, out.bin[at], __float_as_int(out.pp[at]), atlas::D3{out.u[at], out.v[at], out.zz[at]}, atlas::D3{out.wx[at], out.wy[at], out.wz[at]}, a)) {
        atomicAdd(out.left, 1);
        return;
    }
    out.bin[at] = int(a.bin);
    out.u[at] = float(a.q[0]), out.v[at] = float(a.q[1]), out.zz[at] = float(a.q[2]), out.pp[at] = float(a.q[3]);
    out.patch[at] = int(a.patch);
}

// the light that arrives from the sources at ``points`` start points a chain patch, RGB summed, a number each (DeltaChains._pilot)
KERNEL pilot(unsigned n, Scene scene, Pieces pieces, Walk w, int points, float *light) {
    LANE(n);
    float x[7], flux[3];
    tracer::Surface y;
    vec toward;
    real far;
    const int one = lane / points;
    light[lane] = begun(scene, pieces, w, lane, lane - one * points, w.rows ? w.rows[one] : one, x, y, toward, far, flux) ? flux[0] + flux[1] + flux[2] : 0;
}

// ---------------------------------------------------------------------------------------------------- what an edit changes of the arrivals that stand
// (coflo.transport.standing_chains) The start points with a way that meets a box of a shape that moves, each once: list, tally [1] of them. seen [start points]: the build that
// listed a start point last.
KERNEL review(unsigned n, Ways ways, Movers movers, int now, int *seen, int *list, int *tally) {
    LANE(n);
    const float *a = ways.start + size_t(lane) * 4, *b = ways.along + size_t(lane) * 4;
    if (!on_its_way(movers, tracer::read3(a), tracer::read3(b), a[3])) return;
    const int at = __float_as_int(b[3]);
    if (atomicExch(seen + at, now) != now) list[atomicAdd(tally, 1)] = at;
}

struct Stood {                              // the arrivals past the shapes that stand, in the first rows of Arrivals
    const int *place;                       // [start points]: the row of a start point's arrival; -1: it has none
    const int *surface;                     // [NP]: of a patch
    int *gone;                              // [rows]: see Arrivals
    int points, now;                        // start points that stand (those of a larger number are on shapes that move); this build
};

// What start points bring that were walked again (rows ``first`` and on of the arrivals, ``out``: from there on; they have no address yet) beside what they brought past the
// shapes that stand: the same (then the row is left empty), something else, or nothing. The former arrival is taken away unless it is the same, a new one gets its address; the
// patches that lose or gain are marked (touched), and the numbers of their arrivals follow. What no address is found for is left out and counted (out.left).
KERNEL renew(unsigned n, MeshCharts charts, Arrivals a, Stood s, int first, Ends out, int *number, bool *touched) {
    LANE(n);
    const int k = first + int(lane), at = a.at[k], j = at < s.points ? s.place[at] : -1;
    const bool arrives = out.patch[lane] == -1;
    if (j >= 0) {
        // (an arrival of the past lies on a shape that stands: of the same way, and on that surface, it is the same one)
        if (arrives && s.surface[a.patch[j]] == out.bin[lane] && a.events[j] == out.events[lane] && a.wx[j] == out.wx[lane] && a.wy[j] == out.wy[lane] && a.wz[j] == out.wz[lane]
            && a.red[j] == out.red[lane] && a.green[j] == out.green[lane] && a.blue[j] == out.blue[lane]) {
            out.patch[lane] = a.NP;
            return;
        }
        s.gone[j] = s.now;
        touched[a.patch[j]] = true;
        atomicAdd(number + a.patch[j], -1);
    }
    if (!arrives) return;
    atlas::Address to;
    if (!atlas::located(charts, out.bin[lane], __float_as_int(out.pp[lane]), atlas::D3{out.u[lane], out.v[lane], out.zz[lane]}, atlas::D3{out.wx[lane], out.wy[lane], out.wz[lane]}, to)) {
        out.patch[lane] = a.NP;
        atomicAdd(out.left, 1);
        return;
    }
    out.bin[lane] = int(to.bin);
    out.u[lane] = float(to.q[0]), out.v[lane] = float(to.q[1]), out.zz[lane] = float(to.q[2]), out.pp[lane] = float(to.q[3]);
    out.patch[lane] = int(to.patch);
    touched[to.patch] = true;
    atomicAdd(number + to.patch, 1);
}

// the states' part of the arrivals [2, NP, width]: of the patches ``touched`` anew, of the others as it stood (null: anew for all)
KERNEL join(unsigned n, const bool *touched, int NP, int width, const double *anew, const float *stood, float *out) {
    LANE(n);
    out[lane] = !touched || touched[lane / width % NP] ? float(anew[lane]) : stood[lane];
}

// The records of the arrivals (Records): the first ``held`` stand for the rows ``rows`` of the arrivals and are taken away with them; the others are those of the rows ``first`` and on,
// of start points whose number is a multiple of step, with step times their flux.
KERNEL record(unsigned n, Arrivals a, const int *rows, int held, int first, int step, Records r) {
    LANE(n);
    const int k = int(lane) < held ? rows[lane] : first + int(lane) - held;
    if (int(lane) < held) {
        r.patch[lane] = a.gone && a.gone[k] == a.now ? a.NP : a.patch[k];
        return;
    }
    const int p = a.at[k] % step ? a.NP : a.patch[k];
    r.patch[lane] = p;
    if (p >= a.NP) return;
    r.bin[lane] = a.bin[k];
    r.events[lane] = a.events[k];
    float *q = r.place + size_t(lane) * 4, *f = r.flux + size_t(lane) * 3;
    q[0] = a.u[k]; q[1] = a.v[k]; q[2] = a.zz[k]; q[3] = a.pp[k];
    f[0] = step * a.red[k]; f[1] = step * a.green[k]; f[2] = step * a.blue[k];
}

// The records on lobed patches of a split state (row, wholes: its slots, see project) in which a build differs from what stands, of chains of at most ``events`` events: list, tally [1] of them.
// k: the record k is new; -1 - k: the record k of those that stand is gone. (rows: as in ``record``)
KERNEL changed(unsigned n, Arrivals a, Records r, const int *rows, int held, int events, const int *row, int wholes, int *list, int *tally) {
    LANE(n);
    const bool stood = int(lane) < held;
    if (stood && a.gone[rows[lane]] != a.now) return;
    const int p = stood ? a.patch[rows[lane]] : r.patch[lane];
    if (p >= a.NP || r.events[lane] > events || row[p] >= 0 || -1 - row[p] < wholes) return;
    list[atomicAdd(tally, 1)] = stood ? -1 - int(lane) : int(lane);
}

// Records one by one onto the numbers that a part of a split state holds of the light on its patches (target [patches of the part, R, S^2, 3]): what ``project`` and the product with the
// operator's incident directions make of them together. list: of ``changed``; those that are gone count with the opposite sign. of [lobed patches]: the row in the part (-1: in others only).
// E [direction nodes, width]: the incident directions of the R numbers; null: the numbers are the direction nodes. A lane a number and record (without E a lane a record).
KERNEL bring(unsigned n, Arrivals a, Records r, const int *rows, const int *list, const int *row, int wholes, const int *of, const float *E, int R, int width, int S, int A, float *target) {
    LANE(n);
    const int each = E ? R : 1, k = list[lane / each], number = lane % each, at = k < 0 ? -1 - k : k, one = of[-1 - row[k < 0 ? a.patch[rows[at]] : r.patch[at]] - wholes];
    if (one < 0) return;
    const float *q = r.place + size_t(at) * 4, *f = r.flux + size_t(at) * 3, sign = k < 0 ? -1.f : 1.f;
    const Between u(between(q[0], 0.f, 1.f) * (S - 1), S), v(between(q[1], 0.f, 1.f) * (S - 1), S), z(between(q[2], 0.f, 1.f) * (A - 1), A), t(between(q[3], 0.f, 1.f) * (A - 1), A);
    float *mine = target + size_t(one) * R * (S * S * 3);
    float e = 0;
    for (int l = 0; l < 4; ++l) {
        const int node = r.bin[at] * (A * A) + (z.k + (l >> 1)) * A + t.k + (l & 1);
        const float w = sign * z.weight(l >> 1) * t.weight(l & 1);
        if (E) e += w * E[size_t(node) * width + number];
        if (E && l < 3) continue;
        for (int m = 0; m < 4; ++m)
            give(mine + (size_t(E ? number : node) * (S * S) + (u.k + (m >> 1)) * S + v.k + (m & 1)) * 3, (E ? e : w) * u.weight(m >> 1) * v.weight(m & 1), f);
    }
}
