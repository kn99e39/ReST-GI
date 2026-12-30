// C on split states. mix: a matrix per patch on its spatial nodes or cells, the same for every direction; apply: what every entry of the
// link relation adds to the incident state. See coupling_kernel.py.
#include "clusters.cuh"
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
    const bool *unlit;                      // null, or of a patch: it sends nothing now
    const int *order, *listed;              // the entries that read the numbers of their sender, sender after sender, and how many they are [1]; null: every entry in its place
    // For a result that is looked at (LinkCoupling.apply, seen): how the light of an entry lies over its receiver's element where that bends (links_kernels.Links, fans). What such an entry brings is
    // written down (brings [entries, 3]; null: the result is not looked at) and laid on the 4 x 4 cells of the second level by ``lie``, receiver after receiver
    const int *bends;                       // null, or of a patch its number among those that bend and are looked at, or -1
    const bool *black;                      // null, or of a patch: it never sends anything
    const int *arrives, *arriving;          // the entries whose receivers bend, receiver after receiver, and how many they are [1]
    float *brings;
    const int *fans;
    const float *profile;                   // null on uniform charts; else [patches, 2^(finest + 1) - 1]: the shares of a patch's area by level and column
    int finest;
    int by_size;                            // whether the coefficient of an entry counts the cells of its fan by their size (ClusterRelation), or is the plain mean of its segments (KernelLinkRelation)
    float *amounts;                         // the light of all directions on the cells of the lobed patches, first as it lies, then as if it lay evenly [lobed patches, 2, many, 3]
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
    if (entry[0] < 0) return -1;                                                // (a row that holds no entry)
    const int rp = entry[0] / c.NB, sp = entry[1] / c.NB;
    if (!c.inside && (rp >= c.NP || sp >= c.NP)) return -1;
    const int from = c.slots[sp], lobed = -1 - from - c.wholes;
    if (from >= 0 || lobed < 0) return -1;
    return (entry[3] >> 16) < c.levels && c.tabled[lobed] ? -1 : lobed;
}

// The number of an entry's receiver among the patches that bend and are looked at, or -1; also for an entry whose sender never sends anything
FN int bent(const Coupling &c, const int *entry) {
    if (entry[0] < 0) return -1;
    const int rp = entry[0] / c.NB, sp = entry[1] / c.NB;
    return c.bends && rp < c.NP && c.bends[rp] >= 0 && sp < c.NP && !(c.black && c.black[sp]) ? c.bends[rp] : -1;
}

// Two counting sorts, of these entries by their sender and of those whose receivers bend by their receiver: how many every such patch has; then, with the first place of each (next, to), the entries in their
// places. (One pass for both: what takes the time is to read the entries)
KERNEL tally(unsigned n, Coupling c, int *count, int *arriving) {
    LANE(n);
    const int *entry = c.rows + size_t(lane) * 12, k = reader(c, entry), r = bent(c, entry);
    if (k >= 0) atomicAdd(count + k, 1);
    if (r >= 0) atomicAdd(arriving + r, 1);
}

KERNEL sort(unsigned n, Coupling c, int *next, int *order, int *to, int *arrives) {
    LANE(n);
    const int *entry = c.rows + size_t(lane) * 12, k = reader(c, entry), r = bent(c, entry);
    if (order && k >= 0) order[atomicAdd(next + k, 1)] = lane;
    if (arrives && r >= 0) arrives[atomicAdd(to + r, 1)] = lane;
}

// The radiance that a cell of a patch sends in one direction: the bin sb of the patch, and the place (z, p) in it. from: where the patch's numbers are (Coupling.sends)
FN void leaving(const Coupling &c, const Senders &l, int sp, int from, int sb, const Cell &s, float zs, float ps, float *L) {
    const bool wide = s.level < c.levels;
    const float h = float(c.S - 1) / (1 << s.level);
    const Between u((s.i + .5f) * h, c.S), v((s.j + .5f) * h, c.S);
    const int SS = c.S * c.S, AA = c.A * c.A, places = SS + c.wide_cells;
    if (from >= 0) {
        const float *table = c.flat + size_t(from) * places * 3;
        if (wide) take(L, 1, table + (SS + s.number) * 3);
        else for (int k = 0; k < 4; ++k) take(L, u.weight(k >> 1) * v.weight(k & 1), table + ((u.k + (k >> 1)) * c.S + v.k + (k & 1)) * 3);
    } else {
        const Between z(between(zs, 0.f, 1.f) * (c.A - 1), c.A), p(between(ps, 0.f, 1.f) * (c.A - 1), c.A);
        const int slot = -1 - from, lobed = slot - c.wholes;
        float per = 1 / c.area[sp];
        if (lobed >= 0) {
            const float x[4] = {u.weight(0) * v.weight(0), u.weight(0) * v.weight(1), u.weight(1) * v.weight(0), u.weight(1) * v.weight(1)};
            for (int k = c.holds[lobed]; k < c.holds[lobed + 1]; ++k) {
                if (!wide || c.line[k] < 0) {
                    const int stride = c.stride[k], reads = c.reads[k], node = u.k * c.S + v.k;
                    if (reads && !wide) {                                       // from the state where it lies: four nodes of every number, next to each other
                        const float *state = (reads == 1 ? c.state : c.exposed) + c.lies[k] + node * 3, *rest = c.rest + c.rests[k] + node * 3;
                        const int own = l.lobes[9 * c.part[k] + 6], nodes = own ? own : 1 << 30;       // (columns alone: all of them are numbers of the state)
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
}

// Light that arrives at a cell of a patch in the bin rb, spread over a box of it (its middle and half its width along both axes), onto the cell and, where the patch keeps the direction, onto the nodes that the box touches. to: Coupling.takes
FN void land(const Coupling &c, int to, int rb, int number, float zz, float hz, float pp, float hp, const float *L) {
    if (to >= 0) return give(c.onto_flat + (size_t(to) * c.many + number) * 3, 1, L);
    const int slot = -1 - to, inner = c.Ai * c.Ai, top = c.Ai - 1;
    float *cell;
    int step = 3;                                                               // from one direction node to the next
    if (slot >= c.wholes) {
        const int stride = c.strides[slot - c.wholes], rings = c.NB / c.NPHI;
        step = stride < 0 ? -stride : stride;
        cell = c.onto_lobed + c.lands[slot - c.wholes] + size_t(stride < 0 ? rb % c.NPHI * rings + rb / c.NPHI : rb) * inner * step + number * 3;
    } else cell = c.onto_full + (size_t(c.base[slot]) + size_t(rb) * c.span[slot] + number) * inner * 3;
    const float z0 = between(zz - hz, 0.f, 1.f) * top, z1 = between(zz + hz, 0.f, 1.f) * top;
    const float p0 = between(pp - hp, 0.f, 1.f) * top, p1 = between(pp + hp, 0.f, 1.f) * top;
    for (int i = int(z0); i <= least(int(ceilf(z1)), top); ++i) {
        const float w = hat_mean(z0, z1, i);
        for (int j = int(p0); j <= least(int(ceilf(p1)), top); ++j) give(cell + size_t(i * c.Ai + j) * step, w * hat_mean(p0, p1, j), L);
    }
}

// What one entry adds. listed: it is one of ``order``, which the lanes that go through the entries in their places leave out.
FN void couple(const Coupling &c, const Senders &l, unsigned number, bool listed) {
    const int *entry = c.rows + size_t(number) * 12;
    const float *shape = (const float *)entry + 5;                      // coef, zz, hz, pp, hp, zs, ps
    const int row = entry[0], col = entry[1], rp = row / c.NB, sp = col / c.NB, rb = row - rp * c.NB, sb = col - sp * c.NB;
    if (row < 0 || (!c.inside && rp >= c.NP)) return;
    const int to = c.takes[rp];
    if (to == NOBODY || (c.order && !listed && reader(c, entry) >= 0)) return;
    float *brings = c.brings && c.bends[rp] >= 0 && (to >= 0 || -1 - to >= c.wholes) ? c.brings + size_t(number) * 3 : nullptr;
    if (brings) brings[0] = brings[1] = brings[2] = 0;
    if (!c.inside && sp >= c.NP) return;
    const int from = c.sends[sp];
    if (from == NOBODY || (c.unlit && c.unlit[sp])) return;

    // the radiance of the sender's cell towards the receiver
    float L[3] = {0, 0, 0};
    leaving(c, l, sp, from, sb, Cell(entry[3]), shape[5], shape[6], L);
    const float flux = c.area[rp] * c.projected[rb] * shape[0];
    for (int k = 0; k < 3; ++k) L[k] *= flux;
    if (L[0] == 0 && L[1] == 0 && L[2] == 0) return;                            // (a quarter to a half of the entries, in the Dining Room)

    // onto the receiver's cell and, where the direction counts, onto the nodes that the footprint's box touches
    const Cell r(entry[2]);
    if (brings) {
        for (int k = 0; k < 3; ++k) brings[k] = L[k];
        if (to >= 0) return;
        give(c.amounts + ((size_t(-1 - to - c.wholes) * 2 + 1) * c.many + r.number) * 3, 1, L);
    }
    land(c, to, rb, r.number, shape[1], shape[2], shape[3], shape[4], L);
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

// The share of an entry's light that lies on the cell (i, j) of the 4 x 4 of its receiver's patch, as the segments of its link say; evenly where they do not
FN float lies(const Coupling &c, const int *fan, int rp, const Cell &r, int i, int j) {
    const int fine = most(r.level - 2, 0), under = 2 - least(r.level, 2);       // an element of a finer level lies within one of the cells; a coarser one holds 1 << under of them along an axis
    if ((i >> under) != (r.i >> fine) || (j >> under) != (r.j >> fine)) return 0;
    if (!under) return 1;
    const float *share = c.profile ? c.profile + size_t(rp) * ((2 << c.finest) - 1) : nullptr;
    const float whole = share ? most(share[(1 << r.level) - 1 + r.i], 1e-20f) : 0;
    const auto size = [&](int a) { return share ? 4 * share[(4 << r.level) - 1 + 4 * r.i + a] / whole : 1.f; };       // of the cells of the element's column a, 1 in the mean
    float sum = 0;
    for (int k = 0; k < 4; ++k) {
        const unsigned two = (fan[k] & 0xff00ff) + (unsigned(fan[k]) >> 8 & 0xff00ff);
        sum += ((two & 0xffff) + (two >> 16)) * (c.by_size ? size(k) : 1.f);
    }
    if (!(sum > 0)) return share ? share[3 + i] / whole / (1 << under) : 1.f / (1 << 2 * under);
    // what a segment says is light for a unit of area: its cell takes it by its size. (Where the coefficient has counted the cells by their size already, their parts make up the whole.)
    // The segments start in 4 x 4 cells of the element: one in each of these, or four
    const int side = 1 << r.level, a0 = (i & (4 >> r.level) - 1) * side, b0 = (j & (4 >> r.level) - 1) * side;
    float w = 0;
    for (int a = a0; a < a0 + side; ++a) {
        int row = 0;
        for (int b = b0; b < b0 + side; ++b) row += fan[a] >> 8 * b & 255;
        w += row * size(a);
    }
    return w / sum;
}

// The light of the entries whose receivers bend, onto 4 x 4 cells of every one of these. They lie receiver after receiver (arrives): a lane adds up one cell over RUN of them, and gives what it has at the end of
// each receiver. (An entry by itself would give to sixteen cells at a time that all entries beside it give to: 3.6 ms in place of 0.4, Dining Room, 4.9 M such entries.) n: 16 lanes for every RUN of a bound of their number
constexpr int RUN = 128;
KERNEL lie(unsigned n, Coupling c) {
    LANE(n);
    const int cell = lane % 16, first = lane / 16 * RUN, last = least(first + RUN, c.arriving[0]);
    float sum[3] = {0, 0, 0};
    int now = -1;
    const auto done = [&]() {
        if (now < 0 || (sum[0] == 0 && sum[1] == 0 && sum[2] == 0)) return;
        const int to = c.takes[now];
        give((to >= 0 ? c.onto_flat + (size_t(to) * c.many + 5 + cell) * 3 : c.amounts + (size_t(-1 - to - c.wholes) * 2 * c.many + 5 + cell) * 3), 1, sum);
        sum[0] = sum[1] = sum[2] = 0;
    };
    for (int k = first; k < last; ++k) {
        const int number = c.arrives[k], *entry = c.rows + size_t(number) * 12, rp = entry[0] / c.NB, to = c.takes[rp];
        if (rp != now) done(), now = rp;
        if (to == NOBODY || (to < 0 && -1 - to < c.wholes)) continue;
        const float *L = c.brings + size_t(number) * 3;
        if (L[0] == 0 && L[1] == 0 && L[2] == 0) continue;
        const float w = lies(c, c.fans + size_t(number) * 4, rp, Cell(entry[2]), cell >> 2, cell & 3);
        if (w > 0) take(sum, w, L);
    }
    done();
}

// ------------------------------------------------------------------------------------------------- links between clusters (cluster_relation.py)
// What is far crosses in four steps: what the patches that keep directions send in those of the map of their surface (radiate), what every cluster shows of this and of what the others send, which is the same in every direction (rise), the
// links (cross), what arrives at every patch onto its cells or its directions (fall)
struct Links {
    const int *links;                       // [.., 8] (cluster_relation.cu)
    const bool *used;                       // [2, nodes]: whether a link arrives at a node (a patch, always); whether one leaves it
    float *sent, *shown, *arrives;          // [patches that keep directions, T T, 3]: radiance; [nodes, T T, 3]: radiance x area; [patches, T T, 3]: radiance x solid angle, that is the light on a square that faces it
    const float *light;                     // .. as arrives, for reading
    // which cells of a patch the light from far away reaches, by the direction bin it comes from [patches, NB], and those on which nothing lies [patches]; the share of each cell on which nothing lies [patches, CELLS],
    // null: all of all; [patches, T T]: what the light of a patch's links counts for in these cells, below 0: in those on which nothing lies (ClusterRelation, cluster_relation.cu: lay_out)
    const int *clear, *open;
    const float *bare, *laid;
    int NB;
};
struct Reached {                            // .. of a patch for the direction of a texel (at: patch x T T + texel): its cells, and what each of them counts for
    unsigned cells;
    float by;
    bool whole;                             // all that it shows, and all of each cell
    FN Reached(const Clusters &k, const Links &f, int p, size_t at) {
        const int way = k.bins[at];
        const float laid = f.laid[at];
        const unsigned shows = k.cells[at], free = laid < 0 || way == -1 ? f.open[p] : f.clear[size_t(p) * f.NB + (unsigned(way) >> 24)];
        cells = shows & free, by = fabsf(laid), whole = cells == shows && !f.bare;
    }
    FN float of(const Links &f, int p, int j) const { return f.bare ? by * f.bare[p * CELLS + j] : by; }
};
// The area that a patch shows in the direction of a texel, as the links that arrive from there have to count it. (The rows of the patches by themselves are the first ones of the tables: row_at(k, p, texel, 0) is ``at``)
FN float shows_clear(const Clusters &k, const Links &f, int p, int texel, size_t at) {
    if (!(k.seen[at] > 0)) return 0;
    if (!f.bare) return k.seen[at];                     // (its cells share out what the patch has)
    const Reached r(k, f, p, at);
    if (r.whole) return k.seen[at] * r.by;
    const vec d = from_rest(k, k.surface[p], direction(texel / k.T, texel % k.T, k.T));
    float s = 0;
    for (int j = 0; j < CELLS; ++j) s += shown(k, p, r.cells, d, j) * r.of(f, p, j);
    return s;
}
enum { L_TO, L_FROM, L_WAY_TO, L_WAY_FROM, L_COEF = 6, L_ALL = 8 };

KERNEL radiate(unsigned n, Coupling c, Senders l, Clusters k, Links f, const int *directed) {       // directed: which these patches are, in the order of ``sends``
    LANE(n);
    const int D = k.T * k.T, p = directed[lane / D], way = k.bins[size_t(p) * D + lane % D], from = c.sends[p];
    float L[3] = {0, 0, 0}, *to = f.sent + 3 * size_t(lane);
    if (way != -1 && from != NOBODY && !(c.unlit && c.unlit[p]))
        leaving(c, l, p, from, unsigned(way) >> 24, Cell(0), ((way >> 12 & 4095) + .5f) / 4096, ((way & 4095) + .5f) / 4096, L);
    to[0] = L[0], to[1] = L[1], to[2] = L[2];
}

KERNEL rise(unsigned n, Coupling c, Clusters k, Links f) {
    LANE(n);
    const int D = k.T * k.T, node = lane / D, texel = lane % D;
    if (!f.used[k.N + node]) return;
    float sum[3] = {0, 0, 0}, *to = f.shown + 3 * size_t(lane);
    const size_t first = row_at(k, node, texel, 0), cells = c.S * c.S;
    for (int r = 0; r < k.size[node]; ++r) {
        const float a = k.seen[first + r];
        if (!(a > 0)) continue;
        const int p = k.patch[k.begin[node] + r], from = p < c.NP ? c.sends[p] : NOBODY;
        if (from == NOBODY || (c.unlit && c.unlit[p])) continue;
        if (from < 0) take(sum, a, f.sent + 3 * (size_t(-1 - from) * D + texel));
        else if (k.bins[size_t(p) * D + texel] != -1) take(sum, a, c.flat + (from * (cells + c.wide_cells) + cells) * 3);      // the mean of the whole patch: its cell of level 0
    }
    to[0] = sum[0], to[1] = sum[1], to[2] = sum[2];
}

KERNEL cross_over(unsigned n, Clusters k, Links f) {
    LANE(n);
    const int *link = f.links + size_t(lane) * L_ALL, D = k.T * k.T;
    const float coef = __int_as_float(link[L_COEF]);
    if (!(coef > 0)) return;
    const auto place = [&](int way) { return Four((unsigned(way) >> 16) * (k.T / 65535.f) - .5f, (unsigned(way) & 0xffff) * (k.T / 65535.f) - .5f, k.T); };
    const Four a = place(link[L_WAY_TO]), b = place(link[L_WAY_FROM]);
    float L[3] = {0, 0, 0};
    for (int i = 0; i < 4; ++i) take(L, coef * b.w[i], f.shown + 3 * (size_t(link[L_FROM]) * D + b.k[i]));
    if (L[0] == 0 && L[1] == 0 && L[2] == 0) return;
    for (int i = 0; i < 4; ++i) give(f.arrives + 3 * (size_t(link[L_TO]) * D + a.k[i]), a.w[i], L);
}

// What arrives at a patch from the direction of a texel, on all of it. Returns whether that is anything
FN bool arriving_from(const Clusters &k, const Links &f, int p, int texel, size_t at, float *sum) {
    const float *E = f.light + 3 * at;
    sum[0] = sum[1] = sum[2] = 0;
    if (E[0] == 0 && E[1] == 0 && E[2] == 0) return false;
    const float shows = shows_clear(k, f, p, texel, at);
    if (!(shows > 0)) return false;
    take(sum, shows, E);
    return true;
}

// Onto the patches without their directions: a lane takes TILE of the directions of one. Where the result is looked at (cells of the second level, or c.amounts) the light lies on the 4 x 4 cells, on each by its own normal
constexpr int TILE = 16;
KERNEL fall(unsigned n, Coupling c, Clusters k, Links f) {
    LANE(n);
    const int tiles = k.T * k.T / TILE, p = lane / tiles, first = lane % tiles * TILE, to = p < c.NP ? c.takes[p] : NOBODY;
    const bool looked = c.many > 1;
    if (to == NOBODY || (to < 0 && !(looked && c.amounts && -1 - to >= c.wholes)) || !f.used[p]) return;
    float on[CELLS][3] = {}, all[3] = {0, 0, 0}, sum[3];
    for (int texel = first; texel < first + TILE; ++texel) {
        const size_t at = size_t(p) * k.T * k.T + texel;
        if (!arriving_from(k, f, p, texel, at, sum)) continue;
        for (int j = 0; j < 3; ++j) all[j] += sum[j];
        if (!looked) continue;
        const vec d = from_rest(k, k.surface[p], direction(texel / k.T, texel % k.T, k.T));
        const Reached r(k, f, p, at);
        for (int j = 0; j < CELLS; ++j) take(on[j], shown(k, p, r.cells, d, j) * r.of(f, p, j), f.light + 3 * at);
    }
    if (all[0] == 0 && all[1] == 0 && all[2] == 0) return;
    if (to >= 0 && !looked) return give(c.onto_flat + size_t(to) * c.many * 3, 1, all);
    float *cells = to >= 0 ? c.onto_flat + size_t(to) * c.many * 3 : c.amounts + size_t(-1 - to - c.wholes) * 2 * c.many * 3;
    if (to < 0) give(cells + c.many * 3, 1, all);
    for (int j = 0; j < CELLS; ++j) give(cells + (5 + j) * 3, 1, on[j]);
}

// Onto those that keep the direction (directed: which): a lane takes one direction of one. It stands for the box of its texel's solid angle in the bins of the patch (as links_kernels.cu, write)
KERNEL fall_directed(unsigned n, Coupling c, Clusters k, Links f, const int *directed) {
    LANE(n);
    const int D = k.T * k.T, p = directed[lane / D], texel = lane % D, to = c.takes[p], way = k.bins[size_t(p) * D + texel];
    float sum[3];
    if (to == NOBODY || way == -1 || !f.used[p] || !arriving_from(k, f, p, texel, size_t(p) * D + texel, sum)) return;
    const int bin = unsigned(way) >> 24, nz = c.NB / c.NPHI, ring = bin / c.NPHI, sector = bin % c.NPHI;
    const float pi = 3.14159265358979f, z0 = float(ring) / nz, z1 = float(ring + 1) / nz, z = sqrtf(z0 * z0 + ((way >> 12 & 4095) + .5f) / 4096 * (z1 * z1 - z0 * z0)), turn = (sector + ((way & 4095) + .5f) / 4096) / c.NPHI;
    const float omega = 4 * pi / D, ap = least(sqrtf(omega) / 2 / most(sqrtf(most(1 - z * z, 0.f)), .05f) / (2 * pi), float(c.NPHI - 1) / (2 * c.NPHI)), az = omega / (4 * ap * 2 * pi);
    const float lo = between(z - az, 0.f, 1.f), hi = between(z + az, 0.f, 1.f), whole = hi * hi - lo * lo;
    const int c0 = between(int(lo * nz), 0, nz - 1), c1 = between(int(hi * nz), 0, nz - 1), t0 = int(floorf((turn - ap) * c.NPHI)), t1 = int(floorf((turn + ap) * c.NPHI));
    for (int t = t0; t <= t1; ++t)
        for (int r = c0; r <= c1; ++r) {
            const float y0 = float(r) / nz, y1 = float(r + 1) / nz, zlo = most(lo, y0), zhi = least(hi, y1), e0 = float(t) / c.NPHI, plo = most(turn - ap, e0), phi = least(turn + ap, e0 + 1.f / c.NPHI);
            const float w = most(zhi * zhi - zlo * zlo, 0.f) / whole * most(phi - plo, 0.f) / (2 * ap), measure = y1 * y1 - y0 * y0;
            if (!(w > 1e-6f) || zhi <= zlo) continue;
            const float part[3] = {w * sum[0], w * sum[1], w * sum[2]};
            land(c, to, r * c.NPHI + (t % c.NPHI + c.NPHI) % c.NPHI, 0, between(((zhi * zhi + zlo * zlo) / 2 - y0 * y0) / measure, 0.f, 1.f), (zhi * zhi - zlo * zlo) / measure / 2,
                 between(((plo + phi) / 2 - e0) * c.NPHI, 0.f, 1.f), (phi - plo) * c.NPHI / 2, part);
        }
}

struct Mix {
    const float *matrix;                    // [.., rows, cols]
    int rows, cols, bins, numbers;          // numbers: what a node or cell of a direction bin holds
    const int *which, *of, *to;             // per job: its matrix (-1: zeros; -2 - k: the k-th of ``covered``; null: the first), its row in the source and in the target (null: its own number)
    const float *covered;                   // [.., rows, stride]: matrices of patches with a covered part, their first cols columns
    int stride;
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
    if (which != -1) {
        const float *matrix = which >= 0 ? m.matrix + (size_t(which) * m.rows + row) * m.cols : m.covered + (size_t(-2 - which) * m.rows + row) * m.stride;
        const float *from = m.source + size_t((m.of ? m.of[job] : job) * m.bins + bin) * m.cols * m.numbers + x;
        for (int k = 0; k < m.cols; ++k) if (matrix[k] != 0) sum += matrix[k] * from[k * m.numbers];
    }
    *to = m.add ? *to + sum : sum;
}

// What patches with a covered part send from their nodes and from the cells that are read: out [rows, N + wide, N]. The state is first that of the exposed part of the nodes (exposed [rows, N, N]:
// Exposure.operator), a cell's mean is taken over its exposed part (means [rows, N, wide]: Exposure.spread), and factor [patches, N] is what a node's number counts for in the radiance
KERNEL covered_sent(unsigned n, const int *patch, const float *factor, const float *exposed, const float *means, int N, int wide, float *out) {
    LANE(n);
    const int row = lane / ((N + wide) * N), place = lane / N % (N + wide), c = lane % N;
    const float *f = factor + size_t(patch[row]) * N, *e = exposed + size_t(row) * N * N;
    if (place < N) { out[lane] = f[place] * e[place * N + c]; return; }
    float sum = 0;
    for (int k = 0; k < N; ++k) sum += means[(size_t(row) * N + k) * wide + place - N] * f[k] * e[k * N + c];
    out[lane] = sum;
}
