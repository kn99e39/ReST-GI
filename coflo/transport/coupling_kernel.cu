// C on split states. mix: a matrix per patch on its spatial nodes or cells, the same for every direction; apply: what every entry of the
// link relation adds to the incident state. See coupling_kernel.py.
#include "lobes.cuh"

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
    const int *part, *stride;               // .. all of them: whose operator it is (Senders), and how many numbers it has at a place
    const long long *begins;                // .. where its numbers begin in ``numbers`` [S^2 + wide_cells, stride] (lobes: arranged),
    const int *line;                        // .. and its row in ``table``, or -1
    const float *table;                     // radiance x area in the wide cells [.., NB, wide_cells, A^2, 3]
    const float *numbers;                   // fours of floats
    int many;                               // receiving cells of a flat patch
    const int *base, *span;                 // of the k-th full one: its first cell, and its cells per direction bin
    int inner;                              // incident direction nodes (NB Ai^2)
    float *onto_flat, *onto_full;           // flux on the receivers' cells [.., 3], [.., Ai^2, 3]
    float *onto_lobed;                      // .. of the lobed ones: for every direction node its cells [.., 3]
    const long long *lands;                 // of the k-th lobed one: where its light begins there ..
    const int *strides;                     // .. and how far its direction nodes are apart (floats). Below zero: the bins lie sector after sector, ring within sector
    const int *slots;                       // per patch, as ``sends`` where every patch sends
    const int *tabled;                      // lobed ones [n]: whether all parts of the patch have a row in ``table``
    // Where a reader finds the numbers of the k-th part (see ``holds``) at the nodes. reads[k] 0: in ``numbers``, as in the wide cells. 1: in ``state``, an outgoing state as it
    // lies [numbers, S^2, 3], from lies[k] on; the weights of the nodes (at_lobe) are then the reader's to apply. 2: in ``exposed``, the same of the exposed part of the nodes,
    // weights included. With 1 and 2 ``numbers`` holds the wide cells alone, and the numbers of the columns that an operator of direction nodes has besides (Mirror.rest)
    // lie in ``rest`` [columns, S^2, 3] from rests[k] on.
    const int *reads;
    const long long *lies, *rests;
    const float *state, *exposed, *rest;
    const float *at_lobe;                   // 1 / volume of the nodes of the lobed patches [1 or n, S^2]
    int each;                               // .. whether every patch has its own
    const int *order, *listed;              // the entries that read the numbers of their sender, sender after sender, and how many they are [1]; null: every entry in its place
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

// The lobed sender (its number among the lobed patches) of an entry that reads the numbers of its sender: all entries of a lobed sender but those that leave a wide cell of a
// patch whose parts all have a table. -1: another entry. Such an entry goes through tens to hundreds of numbers; beside lanes that read the same sender it finds them in the
// cache, and a warp of them does not wait for lanes that have nothing to read.
FN int reader(const Coupling &c, const int *entry) {
    const int rp = entry[0] / c.NB, sp = entry[1] / c.NB;
    if (!c.inside && (rp >= c.NP || sp >= c.NP)) return -1;
    const int from = c.slots[sp], lobed = -1 - from - c.wholes;
    if (from >= 0 || lobed < 0) return -1;
    return (entry[3] >> 16) < c.levels && c.tabled[lobed] ? -1 : lobed;
}

// A counting sort of these entries by their sender: how many every lobed patch has; then, with the first place of each (next), the entries in their places.
KERNEL tally(unsigned n, Coupling c, int *count) {
    LANE(n);
    const int k = reader(c, c.rows + size_t(lane) * 12);
    if (k >= 0) atomicAdd(count + k, 1);
}

KERNEL sort(unsigned n, Coupling c, int *next, int *order) {
    LANE(n);
    const int k = reader(c, c.rows + size_t(lane) * 12);
    if (k >= 0) order[atomicAdd(next + k, 1)] = lane;
}

// What one entry adds. listed: it is one of ``order``, which the lanes that go through the entries in their places leave out.
FN void couple(const Coupling &c, const Senders &l, unsigned number, bool listed) {
    const int *entry = c.rows + size_t(number) * 12;
    const float *shape = (const float *)entry + 5;                      // coef, zz, hz, pp, hp, zs, ps
    const int row = entry[0], col = entry[1], rp = row / c.NB, sp = col / c.NB, rb = row - rp * c.NB, sb = col - sp * c.NB;
    if (!c.inside && (rp >= c.NP || sp >= c.NP)) return;
    const int to = c.takes[rp], from = c.sends[sp];
    if (to == NOBODY || from == NOBODY) return;
    if (c.order && !listed && reader(c, entry) >= 0) return;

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
                if (!wide || c.line[k] < 0) {
                    const int stride = c.stride[k], reads = c.reads[k], node = u.k * c.S + v.k;
                    if (reads && !wide) {                                       // from the state where it lies: four nodes of every number, next to each other
                        const float *state = (reads == 1 ? c.state : c.exposed) + c.lies[k] + node * 3, *rest = c.rest + c.rests[k] + node * 3;
                        const int nodes = l.lobes[9 * c.part[k] + 6];
                        float w[4] = {x[0], x[1], x[2], x[3]};
                        if (reads == 1) {
                            const float *per = c.at_lobe + (c.each ? size_t(lobed) * SS : 0) + node;
                            w[0] *= per[0]; w[1] *= per[1]; w[2] *= per[c.S]; w[3] *= per[c.S + 1];
                        }
                        glance(l, c.part[k], sb, z, p, [&](int number, float *y) {
                            const float *a = number < nodes ? state + size_t(number) * SS * 3 : rest + size_t(number - nodes) * SS * 3, *d = a + c.S * 3;
                            for (int j = 0; j < 3; ++j) y[j] = w[0] * a[j] + w[1] * a[3 + j] + w[2] * d[j] + w[3] * d[3 + j];
                        }, L);
                        continue;
                    }
                    const float4 *held = (const float4 *)c.numbers + c.begins[k] + size_t(wide ? (reads ? 0 : SS) + s.number : node) * stride;
                    glance(l, c.part[k], sb, z, p, [&](int number, float *y) {
                        const float4 *at = held + number, a = at[0];
                        if (wide) { y[0] = a.x; y[1] = a.y; y[2] = a.z; return; }
                        const float4 b = at[stride], d = at[size_t(c.S) * stride], e = at[size_t(c.S + 1) * stride];
                        y[0] = x[0] * a.x + x[1] * b.x + x[2] * d.x + x[3] * e.x;
                        y[1] = x[0] * a.y + x[1] * b.y + x[2] * d.y + x[3] * e.y;
                        y[2] = x[0] * a.z + x[1] * b.z + x[2] * d.z + x[3] * e.z;
                    }, L);
                    continue;
                }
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
    const int slot = -1 - to, inner = c.Ai * c.Ai, top = c.Ai - 1;
    float *cell;
    int step = 3;                                                               // from one direction node to the next
    if (slot >= c.wholes) {
        const int stride = c.strides[slot - c.wholes], rings = c.NB / c.NPHI;
        step = stride < 0 ? -stride : stride;
        cell = c.onto_lobed + c.lands[slot - c.wholes] + size_t(stride < 0 ? rb % c.NPHI * rings + rb / c.NPHI : rb) * inner * step + r.number * 3;
    } else cell = c.onto_full + (size_t(c.base[slot]) + size_t(rb) * c.span[slot] + r.number) * inner * 3;
    const float z0 = between(shape[1] - shape[2], 0.f, 1.f) * top, z1 = between(shape[1] + shape[2], 0.f, 1.f) * top;
    const float p0 = between(shape[3] - shape[4], 0.f, 1.f) * top, p1 = between(shape[3] + shape[4], 0.f, 1.f) * top;
    for (int i = int(z0); i <= least(int(ceilf(z1)), top); ++i) {
        const float w = hat_mean(z0, z1, i);
        for (int j = int(p0); j <= least(int(ceilf(p1)), top); ++j) give(cell + size_t(i * c.Ai + j) * step, w * hat_mean(p0, p1, j), L);
    }
}

KERNEL apply(unsigned n, Coupling c, Senders l) {
    LANE(n);
    couple(c, l, lane, false);
}

// The entries of ``order``: n is a bound of their number
KERNEL apply_listed(unsigned n, Coupling c, Senders l) {
    LANE(n);
    if (int(lane) < c.listed[0]) couple(c, l, c.order[lane], true);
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
