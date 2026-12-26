// The light that arrives through delta events, as maps on the patches and as a part of a state. See delta_chains.py.
//
// A patch has grids of 2^l x 2^l cells from COARSEST to its own finest level, which is as fine as its arrivals allow. The nodes of all its
// grids lie one after the other in a buffer, the coarsest first, those of the next patch behind them; the cells (from one cell on) in
// another. The kernels of a level run over patches x nodes, the patches with the finest grids first: how many have a level is on the
// device, so there are lanes for as many as the number of arrivals allows, and those without a grid return.
//
// The last part of the file is the pass that makes the arrivals on a scene that kernels can trace (coflo.physical.scene_kernel): ``walk`` and ``pilot``,
// launched with rays (coflo.physical.ray_kernel).
#include "../physical/scene_kernel.cuh"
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
};

struct Maps {
    const int *level;                       // the finest level of a patch, -1 where nothing arrives
    const int *ends;                        // [2, NP]: where its nodes end, and its cells; the finest grid is the last
    const long long *order;                 // the patches by level, the finest first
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

// the finest level of every patch, with per_node arrivals a cell, and the sizes of its grids [2, NP]: nodes, cells
KERNEL levels(unsigned n, const int *count, int per_node, int *level, int *sizes) {
    LANE(n);
    int l = COARSEST;
    while (l < FINEST && count[lane] >= per_node << 2 * (l + 1)) ++l;
    const bool any = count[lane] > 0;
    level[lane] = any ? l : -1;
    sizes[lane] = any ? nodes_below(l + 1) : 0;
    sizes[n + lane] = any ? cells_below(l + 1) : 0;
}

// what a reader needs of a patch [4, NP]: whether there is a map, the first node and the first cell of its finest grid, the cells along an axis
KERNEL guide(unsigned n, Maps m, int *out) {
    LANE(n);
    const int l = m.level[lane];
    out[lane] = l >= 0;
    out[n + lane] = l < 0 ? 0 : first_node(m, lane, l);
    out[2 * n + lane] = l < 0 ? 0 : first_cell(m, lane, l);
    out[3 * n + lane] = l < 0 ? 1 : 1 << l;
}

// every arrival: onto the finest grid of its patch, onto the S x S nodes of an incident state (onto [parts, 2, NP, S^2, 3]: through one event,
// through more), and as a candidate for the direction of its cell. A caustic brings a node of the state some hundred thousand arrivals; in
// ``parts`` sums each of them keeps its digits.
KERNEL lay(unsigned n, Arrivals a, Maps m, int S, int parts, int seed, float *onto) {
    LANE(n);
    const int p = a.patch[lane];
    if (p >= a.NP) return;
    const float f[3] = {a.red[lane], a.green[lane], a.blue[lane]}, mean = (f[0] + f[1] + f[2]) / 3;
    const float u = between(a.u[lane], 0.f, 1.f), v = between(a.v[lane], 0.f, 1.f);
    const int level = m.level[p], side = 1 << level;
    const Between i(u * side, side + 1), j(v * side, side + 1), x(u * (S - 1), S), y(v * (S - 1), S);
    float *grid = m.sums + size_t(first_node(m, p, level)) * 4, *state = onto + (size_t(lane % parts * 2 + (a.events[lane] > 1)) * a.NP + p) * (S * S) * 3;
    for (int k = 0; k < 4; ++k) {
        const float w = i.weight(k >> 1) * j.weight(k & 1);
        float *to = grid + ((i.k + (k >> 1)) * (side + 1) + j.k + (k & 1)) * 4;
        give(to, w, f);
        atomicAdd(to + 3, mean * w * (mean * w));
        give(state + ((x.k + (k >> 1)) * S + y.k + (k & 1)) * 3, x.weight(k >> 1) * y.weight(k & 1), f);
    }
    if (!(mean > 0)) return;
    // each of the ``picks`` groups of arrivals has one winner a cell: the smallest number, drawn so that everyone wins in proportion to its flux
    const float number = -logf(uniform(lane, seed)) / mean;
    atomicMin(m.won + size_t(first_cell(m, p, level) + i.k * side + j.k) * m.picks + lane % m.picks, (long long)(__float_as_int(number)) << 32 | lane);
}

// ---------------------------------------------------------------------------------------------------- irradiance
// the sums of a level from those of the next finer one: a hat is a sum of finer hats. (The squares of its weights are not; the same rule comes
// close, and is exact for arrivals at the nodes.)
KERNEL coarser(unsigned n, Maps m, int level) {
    LANE(n);
    const int side = (1 << level) + 1, node = lane % (side * side), p = m.order[lane / (side * side)], i = node / side, j = node % side;
    if (m.level[p] <= level) return;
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
KERNEL refine(unsigned n, Maps m, Charts c, int level) {
    LANE(n);
    const int side = (1 << level) + 1, node = lane % (side * side), p = m.order[lane / (side * side)], i = node / side, j = node % side;
    if (m.level[p] < level) return;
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
KERNEL keep(unsigned n, Maps m, int level, float threshold) {
    LANE(n);
    const int side = (1 << level) + 1, node = lane % (side * side), p = m.order[lane / (side * side)], i = node / side, j = node % side;
    if (m.level[p] < level) return;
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
KERNEL winners(unsigned n, Maps m, int level) {
    LANE(n);
    const int side = 1 << level, group = lane % m.picks, one = lane / m.picks, cell = one % (side * side), p = m.order[one / (side * side)], i = cell / side, j = cell % side;
    if (m.level[p] <= level) return;
    const long long *from = m.won + size_t(first_cell(m, p, level + 1) + 2 * i * (2 * side) + 2 * j) * m.picks + group;
    long long best = NOBODY;
    for (int k = 0; k < 4; ++k) best = least(best, from[((k >> 1) * (2 * side) + (k & 1)) * m.picks]);
    m.won[size_t(first_cell(m, p, level) + cell) * m.picks + group] = best;
}

// the directions of the cells of the patches whose finest level this is: the group's winner, else the best of the other groups in the cell, else
// what the next coarser cell has
KERNEL directions(unsigned n, Arrivals a, Maps m, int level) {
    LANE(n);
    const int side = 1 << level, group = lane % m.picks, one = lane / m.picks, cell = one % (side * side), p = m.order[one / (side * side)], i = cell / side, j = cell % side;
    if (m.level[p] != level) return;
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
    const int *surface;                     // [patches]: its surface of the carrier
    const int *step, *shift;                // the numbers of a start point (DeltaChains._numbers): [dims] steps and [patches, dims] shifts, 32 bits each
    const bool *chain;                      // [surfaces of the carrier]: the chain surfaces
    const float *point, *normal, *density;  // start points that are given lane by lane ([n, 3] each; null: from the pieces), and the chart's density there (null: 1)
    int patches, dims;
    int offset;                             // the number of the launch's first start point
    int events;                             // of the longest chain
    int charted;                            // whether the walk addresses its arrivals (else it leaves them with the patch -1, see ``arrive``)
    unsigned seed;
};

struct Ends {                               // the arrays of Arrivals, to write
    int NP;
    int *patch, *bin, *events;
    float *u, *v, *zz, *pp, *wx, *wy, *wz, *red, *green, *blue;
    int *left;                              // [1]: the arrivals that are left without an address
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
// included. True where light arrives: flux [3] is then radiance / density x cosine x the chart's density, and ``toward`` where it comes from.
FN bool begun(const Scene &scene, const Pieces &pieces, const Walk &w, unsigned lane, unsigned index, int row, float *x, tracer::Surface &y, vec &toward, float *flux) {
    using namespace tracer;
    for (int j = 0; j < w.dims; ++j) x[j] = fminf(float(index * unsigned(w.step[j]) + unsigned(w.shift[size_t(row) * w.dims + j])) * 0x1p-32f, 1 - 0x1p-24f);
    float p[3], n[3], density = 1;
    if (w.point) {
        for (int a = 0; a < 3; ++a) p[a] = w.point[size_t(lane) * 3 + a], n[a] = w.normal[size_t(lane) * 3 + a];
        if (w.density) density = w.density[lane];
    } else
        on_pieces(pieces, row, x[0], x[1], p, n);
    const vec normal = read3(n), down = -1 * normal;
    const Hit hit = nearest(scene.world, read3(p) + PROBE * normal, down, 0, 2 * PROBE);
    if (hit.prim < 0) return false;
    y = surface(scene, hit);
    if (y.light >= 0 || y.surface != w.surface[row]) return false;
    face(y, down);
    const Lit lit = towards(scene, y.p, x[2], again(scene, x[2]), x[3]);
    if (!(lit.pdf > 0) || !reaches(scene, y, lit.d, lit.distance)) return false;
    const real scale = most(dot(y.ng, lit.d), 0_r) * density / lit.pdf;
    for (int c = 0; c < 3; ++c) flux[c] = float(lit.L[c] * scale);
    toward = lit.d;
    return true;
}

// The record of a lane's arrival. Where the walk does not address (charted 0), or the charts' function leaves the hit to the carrier, the patch is -1 and the places of
// the address hold what an address is made from: ``bin`` the surface, ``pp`` the bits of its triangle's number, (u, v, zz) the point (DeltaChains._settle).
FN void arrive(const MeshCharts &charts, const Walk &w, const Ends &out, unsigned lane, const tracer::Surface &y, vec toward, int events, const float *flux) {
    out.events[lane] = events;
    out.wx[lane] = float(toward.x), out.wy[lane] = float(toward.y), out.wz[lane] = float(toward.z);
    out.red[lane] = flux[0], out.green[lane] = flux[1], out.blue[lane] = flux[2];
    atlas::Address a;
    if (w.charted && atlas::located(charts, y.surface, y.prim, atlas::D3{y.p.x, y.p.y, y.p.z}, atlas::D3{toward.x, toward.y, toward.z}, a)) {
        out.bin[lane] = int(a.bin);
        out.u[lane] = float(a.q[0]), out.v[lane] = float(a.q[1]), out.zz[lane] = float(a.q[2]), out.pp[lane] = float(a.q[3]);
        out.patch[lane] = int(a.patch);
        return;
    }
    out.bin[lane] = y.surface, out.pp[lane] = __int_as_float(y.prim);
    out.u[lane] = float(y.p.x), out.v[lane] = float(y.p.y), out.zz[lane] = float(y.p.z);
    out.patch[lane] = -1;
    if (w.charted) atomicAdd(out.left, 1);
}

// Every start point of a launch: its light, the chain of events, the arrival. A lane that arrives nowhere keeps the patch NP. The numbers of an event after the first
// are tracer::uniform of (start point, event), so that a pass in several launches is the pass in one.
KERNEL walk(unsigned n, Scene scene, MeshCharts charts, Pieces pieces, Walk w, Ends out) {
    LANE(n);
    using namespace tracer;
    out.patch[lane] = out.NP;
    const unsigned at = unsigned(w.offset) + lane;
    int row = 0, above = w.patches;
    while (above - row > 1) {                                           // the patch of the start point (``owners``)
        const int k = (row + above) / 2;
        if (w.first[k] <= int(at)) row = k; else above = k;
    }
    float x[7], flux[3];
    Surface y;
    vec toward;
    if (!begun(scene, pieces, w, lane, at - unsigned(w.first[row]), row, x, y, toward, flux)) return;
    for (int c = 0; c < 3; ++c) flux[c] *= w.area[row];
    vec o = y.p, d = toward;
    int events = 0;
    for (int step = 0; step <= w.events; ++step) {
        if (step) {
            const Hit hit = nearest(scene.world, o, d, 0, FAR);
            if (hit.prim < 0) return;
            y = surface(scene, hit);
            if (y.light >= 0) return;                                   // an emitter absorbs
            face(y, d);
            toward = -1 * d;
        }
        const vec wi = to_local(y, toward);
        if (!(wi.z > real(1e-6)) || y.surface < 0) return;
        if (!w.chain[y.surface]) {                                      // the first surface off the chain
            if (step) arrive(charts, w, out, lane, y, toward, events, flux);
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

// The arrivals that a walk left without an address, where the charts' function answers them: the records of a walk that addresses, to the bit. What it does not answer
// stays as it is and is counted.
KERNEL settle(unsigned n, MeshCharts charts, Ends out) {
    LANE(n);
    if (out.patch[lane] != -1) return;
    atlas::Address a;
    if (!atlas::located(charts, out.bin[lane], __float_as_int(out.pp[lane]), atlas::D3{out.u[lane], out.v[lane], out.zz[lane]}, atlas::D3{out.wx[lane], out.wy[lane], out.wz[lane]}, a)) {
        atomicAdd(out.left, 1);
        return;
    }
    out.bin[lane] = int(a.bin);
    out.u[lane] = float(a.q[0]), out.v[lane] = float(a.q[1]), out.zz[lane] = float(a.q[2]), out.pp[lane] = float(a.q[3]);
    out.patch[lane] = int(a.patch);
}

// the light that arrives from the sources at ``points`` start points a chain patch, RGB summed, a number each (DeltaChains._pilot)
KERNEL pilot(unsigned n, Scene scene, Pieces pieces, Walk w, int points, float *light) {
    LANE(n);
    float x[7], flux[3];
    tracer::Surface y;
    vec toward;
    const int row = lane / points;
    light[lane] = begun(scene, pieces, w, lane, lane - row * points, row, x, y, toward, flux) ? flux[0] + flux[1] + flux[2] : 0;
}
