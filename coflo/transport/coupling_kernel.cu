// C on split states. mix: a matrix per patch on its spatial nodes or cells, the same for every direction; apply: what every entry of the
// link relation adds to the incident state. See coupling_kernel.py.
#include "../physical/kernel.cuh"

constexpr int NOBODY = -(1 << 30);          // split_states.NOBODY

struct Coupling {
    const int *rows;                        // the relation's entries, 12 numbers each (links_kernels.COLUMNS)
    int NP, NB, NPHI;                       // patches of the states; direction bins, azimuth sectors
    int S, A, Ai;                           // nodes of the outgoing state (space, angle) and of the incident state (angle)
    int inside;                             // whether every entry joins patches of the states
    const int *takes, *sends;               // per patch: the row of a flat one, -1 - k for the k-th of the others: full ones, and from ``wholes`` on lobed ones; NOBODY:
    int wholes;                             // .. receives, or sends, nothing
    const float *area, *projected;          // of the patches, of the direction bins
    int levels, wide_cells;                 // the levels of cells wider than the node spacing, and the number of these cells
    const float *flat;                      // flat patches: radiance at the nodes, then in the wide cells [n, S^2 + wide_cells, 3]
    const float *wide, *values, *bare;      // full ones: wide cells [n, NB, wide_cells, A^2, 3]; the state; its rows on patches with a covered part
    const int *own;                         // .. the row of a full patch among these, or -1
    const float *at_angle, *at_place;       // 1 / volume of a direction node [A^2]; of a spatial node of a full patch [n, S^2]
    const int *holds;                       // lobed ones [n + 1]: the first of its parts among ..
    const int *part;                        // .. all of them: whose operator it is,
    const long long *begins;                // .. where its numbers begin in ``numbers`` [S^2 + wide_cells, stride] (lobes: arranged),
    const int *line;                        // .. and its row in ``table``, or -1
    const float *table;                     // radiance x area in the wide cells [.., NB, wide_cells, A^2, 3]
    const float *numbers, *share;           // fours of floats. share: what a number gives at the corners of a cell of directions, colour after colour (lobes: near)
    const int *first, *of;                  // the numbers that such a cell takes light from: of[first[cell]] ..
    const int *lobes;                       // [operators, 7]: where its lists begin in ``first``, ``of`` and ``share``; its colours; its numbers: direction nodes, columns; nodes of a bin
    int many;                               // receiving cells of a flat patch
    const int *base, *span;                 // of the k-th of the others: its first cell, and its cells per direction bin
    int inner;                              // incident direction nodes (NB Ai^2)
    float *onto_flat, *onto_full;           // flux on the receivers' cells [.., 3], [.., Ai^2, 3]
    float *onto_lobed;                      // .. [inner, cells, 3] for a patch
};

struct Cell {
    int level, i, j, number;                // number: among the cells of all levels
    FN Cell(int code) : level(code >> 16), i((code >> 8) & 255), j(code & 255), number(((1 << 2 * level) - 1) / 3 + (i << level) + j) {}
};

// mean of the hat of node k over [lo, hi], in units of the node spacing (link_coupling.hat_means)
FN float hat_mean(float lo, float hi, int k) {
    const float a = lo - k, b = hi - k;
    if (!(hi > lo)) return most(1 - .5f * fabsf(a + b), 0.f);
    const float a0 = between(a, -1.f, 0.f), b0 = between(b, -1.f, 0.f), a1 = between(a, 0.f, 1.f), b1 = between(b, 0.f, 1.f);
    return ((b0 - a0) * (1 + .5f * (a0 + b0)) + (b1 - a1) * (1 - .5f * (a1 + b1))) / most(hi - lo, 1e-30f);
}

// The light that one part of a lobed patch sends in one direction from one place, for a unit of area: z, p where the direction lies in its bin. The
// lists are those of the sector at azimuth 0; in another one the numbers are taken from as many sectors further.
FN void glance(const Coupling &c, int part, int bin, const Between &z, const Between &p, bool wide, int place, const float *x, float *L) {
    const int *m = c.lobes + 7 * c.part[part], ring = bin / c.NPHI, sector = bin % c.NPHI, nodes = m[4], columns = m[5], inner = m[6];
    const int stride = nodes + c.NPHI * columns, *first = c.first + m[0] + (ring * (c.A - 1) + z.k) * (c.A - 1) + p.k, *of = c.of + m[1];
    const float4 *share = (const float4 *)c.share + m[2], *held = (const float4 *)c.numbers + c.begins[part] + size_t(place) * stride;
    const float w[4] = {z.weight(0) * p.weight(0), z.weight(0) * p.weight(1), z.weight(1) * p.weight(0), z.weight(1) * p.weight(1)};
    const bool coloured = m[3] == 3;
    for (int k = first[0], last = first[1]; k < last; ++k) {
        const int node = of[k] & 0xffff, turned = (of[k] >> 16) + sector, turn = turned < c.NPHI ? turned : turned - c.NPHI;
        const float4 *at = held + node + turn * (node < nodes ? inner : columns), a = share[coloured ? 3 * k : k];
        float r, g, b;
        if (wide) { const float4 s = at[0]; r = s.x; g = s.y; b = s.z; }
        else {
            const float4 s = at[0], t = at[stride], u = at[size_t(c.S) * stride], v = at[size_t(c.S + 1) * stride];
            r = x[0] * s.x + x[1] * t.x + x[2] * u.x + x[3] * v.x;
            g = x[0] * s.y + x[1] * t.y + x[2] * u.y + x[3] * v.y;
            b = x[0] * s.z + x[1] * t.z + x[2] * u.z + x[3] * v.z;
        }
        const float red = w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w;
        L[0] += red * r;
        if (coloured) {
            const float4 d = share[3 * k + 1], e = share[3 * k + 2];
            L[1] += (w[0] * d.x + w[1] * d.y + w[2] * d.z + w[3] * d.w) * g;
            L[2] += (w[0] * e.x + w[1] * e.y + w[2] * e.z + w[3] * e.w) * b;
        } else { L[1] += red * g; L[2] += red * b; }
    }
}

KERNEL apply(unsigned n, Coupling c) {
    LANE(n);
    const int *entry = c.rows + size_t(lane) * 12;
    const float *shape = (const float *)entry + 5;                      // coef, zz, hz, pp, hp, zs, ps
    const int row = entry[0], col = entry[1], rp = row / c.NB, sp = col / c.NB, rb = row - rp * c.NB, sb = col - sp * c.NB;
    if (!c.inside && (rp >= c.NP || sp >= c.NP)) return;
    const int to = c.takes[rp], from = c.sends[sp];
    if (to == NOBODY || from == NOBODY) return;

    // the radiance of the sender's cell towards the receiver
    float L[3] = {0, 0, 0};
    const Cell s(entry[3]);
    const bool wide = s.level < c.levels;
    const float h = float(c.S - 1) / (1 << s.level);
    const Between u((s.i + .5f) * h, c.S), v((s.j + .5f) * h, c.S);
    const int SS = c.S * c.S, AA = c.A * c.A, places = SS + c.wide_cells;
    if (from >= 0) {
        const float *table = c.flat + size_t(from) * places * 3;
        if (wide) take(L, 1, table + (SS + s.number) * 3);
        else for (int k = 0; k < 4; ++k) take(L, u.weight(k >> 1) * v.weight(k & 1), table + ((u.k + (k >> 1)) * c.S + v.k + (k & 1)) * 3);
    } else {
        const Between z(between(shape[5], 0.f, 1.f) * (c.A - 1), c.A), p(between(shape[6], 0.f, 1.f) * (c.A - 1), c.A);
        const int slot = -1 - from, lobed = slot - c.wholes;
        float per = 1 / c.area[sp];
        if (lobed >= 0) {
            const float x[4] = {u.weight(0) * v.weight(0), u.weight(0) * v.weight(1), u.weight(1) * v.weight(0), u.weight(1) * v.weight(1)};
            for (int k = c.holds[lobed]; k < c.holds[lobed + 1]; ++k) {
                if (!wide || c.line[k] < 0) { glance(c, k, sb, z, p, wide, wide ? SS + s.number : u.k * c.S + v.k, x, L); continue; }
                const float *at = c.table + ((size_t(c.line[k]) * c.NB + sb) * c.wide_cells + s.number) * AA * 3;
                for (int a = 0; a < 4; ++a) take(L, z.weight(a >> 1) * p.weight(a & 1), at + ((z.k + (a >> 1)) * c.A + p.k + (a & 1)) * 3);
            }
        } else {
            const int covered = wide ? -1 : c.own[slot];
            const float *state = covered < 0 ? c.values + size_t(slot * c.NB + sb) * SS * AA * 3 : c.bare + size_t(covered * c.NB + sb) * SS * AA * 3;
            const float *cell = c.wide + (size_t(slot * c.NB + sb) * c.wide_cells + s.number) * AA * 3;
            for (int a = 0; a < 4; ++a) {
                const int angle = (z.k + (a >> 1)) * c.A + p.k + (a & 1);
                const float w = z.weight(a >> 1) * p.weight(a & 1) * c.at_angle[angle];
                if (wide) take(L, w, cell + angle * 3);
                else for (int k = 0; k < 4; ++k) {
                    const int node = (u.k + (k >> 1)) * c.S + v.k + (k & 1);
                    take(L, w * u.weight(k >> 1) * v.weight(k & 1) * c.at_place[slot * SS + node], state + size_t(node * AA + angle) * 3);
                }
            }
            per /= c.projected[sb];
        }
        for (int k = 0; k < 3; ++k) L[k] *= per;
    }
    const float flux = c.area[rp] * c.projected[rb] * shape[0];
    for (int k = 0; k < 3; ++k) L[k] *= flux;

    // onto the receiver's cell and, where the direction counts, onto the nodes that the footprint's box touches
    const Cell r(entry[2]);
    if (to >= 0) return give(c.onto_flat + (size_t(to) * c.many + r.number) * 3, 1, L);
    const int slot = -1 - to, span = c.span[slot], inner = c.Ai * c.Ai;
    const bool lobed = slot >= c.wholes;
    float *cell = lobed ? c.onto_lobed + (size_t(c.base[slot]) * c.inner + size_t(rb * inner) * span + r.number) * 3
                        : c.onto_full + (size_t(c.base[slot]) + size_t(rb) * span + r.number) * inner * 3;
    const int step = lobed ? span * 3 : 3, top = c.Ai - 1;                      // from one direction node to the next
    const float z0 = between(shape[1] - shape[2], 0.f, 1.f) * top, z1 = between(shape[1] + shape[2], 0.f, 1.f) * top;
    const float p0 = between(shape[3] - shape[4], 0.f, 1.f) * top, p1 = between(shape[3] + shape[4], 0.f, 1.f) * top;
    for (int i = int(z0); i <= least(int(ceilf(z1)), top); ++i) {
        const float w = hat_mean(z0, z1, i);
        for (int j = int(p0); j <= least(int(ceilf(p1)), top); ++j) give(cell + size_t(i * c.Ai + j) * step, w * hat_mean(p0, p1, j), L);
    }
}

struct Mix {
    const float *matrix;                    // [.., rows, cols]
    int rows, cols, bins, numbers;          // numbers: what a node or cell of a direction bin holds
    const int *which, *of, *to;             // per job: its matrix (-1: zeros; null: the first), its row in the source and in the target (null: its own number)
    const float *source;                    // [.., bins, cols, numbers]
    float *target;                          // [.., bins, rows, numbers]
    int add;                                // onto what the target holds, or in its place
};

// A group of lanes takes up to 32 neighbouring numbers in 8 rows of one bin: it reads the same few lines of the source again and
// again, which stay in the cache beside it. All lanes of a warp are in one row, so a zero of the matrix spares them the read.
KERNEL mix(unsigned n, Mix m) {
    LANE(n);
    const unsigned tile = m.numbers < 32 ? m.numbers : 32, tiles = (m.numbers + tile - 1) / tile;
    const unsigned a = lane / tile, row = a % m.rows, b = a / m.rows, x = b % tiles * tile + lane % tile, c = b / tiles, bin = c % m.bins, job = c / m.bins;
    if (x >= m.numbers) return;
    const int which = m.which ? m.which[job] : 0;
    float *to = m.target + (size_t((m.to ? m.to[job] : job) * m.bins + bin) * m.rows + row) * m.numbers + x;
    float sum = 0;
    if (which >= 0) {
        const float *matrix = m.matrix + (size_t(which) * m.rows + row) * m.cols;
        const float *from = m.source + size_t((m.of ? m.of[job] : job) * m.bins + bin) * m.cols * m.numbers + x;
        for (int k = 0; k < m.cols; ++k) if (matrix[k] != 0) sum += matrix[k] * from[k * m.numbers];
    }
    *to = m.add ? *to + sum : sum;
}
