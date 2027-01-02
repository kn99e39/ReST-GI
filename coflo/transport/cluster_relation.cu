// The relation among the surfaces of a scene in two parts: what is far, by links between clusters of patches, and what is near, by rays. See cluster_relation.py.
#include "../physical/scene_kernel.cuh"
#include "../geometry/mesh_address.cuh"
#include "../physical/movers.cuh"
#include "clusters.cuh"

constexpr int LINK = 8;                 // numbers of a link (cluster_relation.LINK)
constexpr int WIDTH = 12;               // numbers of an entry (links_kernels.COLUMNS)
// The fixed samples of the relation (ClusterRelation(segments=, rays=)): nothing is defined by default, and the text below is then the one with sixteen of each. The finer sets hold the sixteen: the segments 0 .. 15 of
// a link and the rays 0 .. 15 of a direction bin are those of the default, whatever comes after them (worklog 174)
#ifndef LINK_SEGMENTS
#define LINK_SEGMENTS 16
#endif
#ifndef BIN_RAYS
#define BIN_RAYS 16
#endif
constexpr int SEGMENTS = LINK_SEGMENTS; // of a link: 16 times a power of two, 256 at most
constexpr int PER_BIN = BIN_RAYS;       // the rays of a direction bin: 16, 64 or 256: every cell of the patch sends one, four or sixteen of them
constexpr int SHARES = SEGMENTS / CELLS, TURNS = PER_BIN / CELLS;
constexpr int WORDS = SEGMENTS / 32;    // of the segments of a link as bits, where they are more than sixteen: masks [links, 3, WORDS]: those that count; those of them that pass the shapes that stand; those that are asked again
constexpr float NEAR_PI = 3.14159265358979f;
enum { TO, FROM, WAY_TO, WAY_FROM, REACH, BITS, COEF, SPARE };      // of a link: the node that receives, the one that sends; where the direction lies on the map of each (packed); 1 / squared distance, and what the map makes too little of it (shortened); the
                                                                    // segments that count (bits 16 .. 31) and those of them that pass the shapes that stand (0 .. 15), with more than sixteen segments how many they are; the visible share over the squared distance
enum { MADE, OPEN, ASKED, LOOKED, ENTRIES, NEAR, QUEUE };                 // what an update counts (cluster_relation.py): links made; links whose way meets a box, and those of them of which a segment does; rays; entries; then the pairs of
                                                                    // every round

struct Rule {                           // what is far (cluster_relation.py)
    const float *fine;                  // of a surface: the solid angle up to which a part of it that sends is small enough
    float wide;                         // the same for a patch that receives
    const float *times;                 // null, or of a surface: how many times as large both may be where a patch of it receives
};

// Which way out of its own body a patch sees, found once (``looks_out``): of what lies outside of the body it can see something in these directions alone, wherever the body goes
struct Outlook {
    const int *kind;                    // [patches]: the bit of the body that a patch belongs to (0: none that is kept); null: nothing is known
    const unsigned *free;               // [patches, T T / 32]: a bit for every texel of the map of directions, in the frame of the patch's surface: whether anything of the patch sees out anywhere within SPREAD of it
    const float *ball;                  // [8, 4]: a ball around each body, by its bit, as it stands now
};
constexpr float SPREAD = .325f;         // tangent of 18 degrees: a texel reaches 8 from its middle, and the ends of a link's segments spread over a direction bin, 10 around its middle

FN float angle(float area, float d2) { return area / (d2 + area / NEAR_PI); }
FN float squared(vec a) { return dot(a, a); }

// whether two patches are far enough apart: one link stands for them, or for the patch that receives and a cluster that holds the other one
FN bool far_apart(const Clusters &c, const Rule &u, int to, int from) {
    const float d2 = squared(read(c.middle + 3 * size_t(from)) - read(c.middle + 3 * size_t(to)));
    const float times = u.times ? u.times[c.surface[to]] : 1.f;
    return angle(c.section[from], d2) <= times * u.fine[c.surface[from]] && angle(c.section[to], d2) <= times * u.wide;
}

// ------------------------------------------------------------------------------------------------- far: the links
FN int packed(float x, float y, int T) {        // a place on the map of directions, in 65535ths of its edge
    const float a = between((x + .5f) / T, 0.f, 1.f), b = between((y + .5f) / T, 0.f, 1.f);
    return int(unsigned(a * 65535 + .5f) << 16 | unsigned(b * 65535 + .5f));
}
FN Four unpacked(int way, int T) { return Four((unsigned(way) >> 16) * (T / 65535.f) - .5f, (unsigned(way) & 0xffff) * (T / 65535.f) - .5f, T); }

// What a patch shows between the texels is read as the mean of the four around, and so is what it takes. The area that a flat one shows is linear in the direction as a vector: the mean is what it shows in the mean of the four directions, which
// is shorter than a direction by this much (1 % on the mean for 16 x 16 texels). A link makes up for it
FN float shortened(const Four &f, int T) {
    vec sum = {0, 0, 0};
    for (int k = 0; k < 4; ++k) sum = sum + f.w[k] * direction(f.k[k] / T, f.k[k] % T, T);
    return norm(sum);
}

// Whether no normal of a node turns towards any point of another one: all lie within the angle a of their axis, all points of the other within b (sine: open) of the way there, and the axis makes more than 90 degrees + a + b with it
FN bool averted(const float *axis, float cosine, float open) {
    const float ca = between(axis[3], -1.f, 1.f), sa = sqrtf(1 - ca * ca), cb = sqrtf(most(1 - open * open, 0.f));
    return ca * cb - sa * open > 0 && cosine <= -(sa * cb + ca * open);         // (a + b under 90 degrees)
}

// From pairs of nodes down their trees to the links: a patch and a node that are far enough apart stand as one link, of any other pair the node that is too large (of two the one that is so by more) gives way to its two parts; a cluster
// that receives always is. Pairs of patches that are not far enough apart are left to the rays. A lane takes a pair and follows it for ``steps`` steps at most, those pairs first that it met first: what it leaves to the next round is then as wide as it can be, and
// every pair of it goes to a lane of its own
KERNEL descend(unsigned n, Clusters c, Rule u, Outlook o, const int *queue, int *next, int *links, int first, int *tally, int round, int queue_room, int link_room, int steps) {
    LANE(n);
    if (int(lane) >= least(tally[QUEUE + round], queue_room)) return;
    constexpr int ROOM = 64;
    int line[ROOM][2], begin = 0, end = 1;                                  // the pairs that wait, begin .. end - 1, around the line
    line[0][0] = queue[2 * lane], line[0][1] = queue[2 * lane + 1];
    for (int step = 0; begin < end && step < steps && end - begin < ROOM; ++step, ++begin) {
        const int to = line[begin % ROOM][0], from = line[begin % ROOM][1];
        const float *br = c.ball + 4 * size_t(to), *bs = c.ball + 4 * size_t(from), *ar = c.axis + 4 * size_t(to), *as = c.axis + 4 * size_t(from);
        const bool many_r = to >= c.P, many_s = from >= c.P, pair = !many_r && !many_s;
        if (pair && to == from) continue;
        const vec way = read(bs) - read(br);
        const float d2 = squared(way), d = sqrtf(d2), reach = br[3] + bs[3];
        if (d > reach && (averted(ar, dot(read(ar), way) / d, reach / d) || averted(as, -dot(read(as), way) / d, reach / d))) continue;
        const float times = u.times ? u.times[c.surface[to]] : 1.f, fine = times * u.fine[c.surface[from]], wide = times * u.wide, size_s = angle(c.section[from], d2), size_r = angle(c.section[to], d2);
        const bool too_s = size_s > fine, too_r = many_r || size_r > wide;
        bool far = !too_s && !too_r;
        if (pair) far = far_apart(c, u, to, from);
        else if (far) {                                                     // .. and so is every pair of their patches
            const float gap = most(d - c.spread[to] - c.spread[from], 1e-6f);
            far = d > reach && angle(c.widest[from], gap * gap) <= fine && angle(c.widest[to], gap * gap) <= wide;
        }
        if (far) {
            const vec between_middles = read(c.middle + 3 * size_t(from)) - read(c.middle + 3 * size_t(to));
            const float r2 = squared(between_middles);
            const vec w = 1 / sqrtf(r2) * between_middles, wr = at_rest(c, c.surface[to], w), ws = at_rest(c, c.surface[from], -1 * w);
            float x[2], y[2];
            on_map(wr, c.T, x[0], y[0]), on_map(ws, c.T, x[1], y[1]);
            if (const int own = o.kind ? o.kind[to] : 0) {                  // (seen from a ship most of what is around it is behind the ship: such links were made, asked, and let nothing pass)
                const float *ball = o.ball + 4 * (__ffs(own) - 1), apart = ball[3] + bs[3];
                const int k = between(int(floorf(x[0] + .5f)), 0, c.T - 1) * c.T + between(int(floorf(y[0] + .5f)), 0, c.T - 1);
                if (o.kind[c.patch[c.begin[from]]] != own && squared(read(ball) - read(bs)) > apart * apart && !(o.free[size_t(to) * (c.T * c.T / 32) + k / 32] >> (k % 32) & 1)) continue;
            }
            const Four a(x[0], y[0], c.T), b(x[1], y[1], c.T);
            float shows_r = 0, shows_s = 0;
            const int D = c.T * c.T;
            for (int k = 0; k < 4; ++k) shows_r += a.w[k] * c.shows[size_t(to) * D + a.k[k]], shows_s += b.w[k] * c.shows[size_t(from) * D + b.k[k]];
            if (!(shows_r > 0) || !(shows_s > 0)) continue;
            const int k = atomicAdd(tally + MADE, 1);
            if (k >= link_room) continue;                                   // (the host sees that the room is too little)
            int *l = links + (size_t(first) + k) * LINK;
            l[TO] = to, l[FROM] = from, l[WAY_TO] = packed(x[0], y[0], c.T), l[WAY_FROM] = packed(x[1], y[1], c.T);
            l[REACH] = __float_as_int(1 / (r2 * shortened(a, c.T) * shortened(b, c.T))), l[BITS] = 0, l[COEF] = 0, l[SPARE] = 0;
            continue;
        }
        if (pair) continue;
        const bool by_s = too_s == too_r ? size_s * wide >= size_r * fine : too_s, split_s = many_s && (by_s || !many_r);
        const int *parts = c.child + 2 * size_t(split_s ? from : to);
        for (int k = 0; k < 2; ++k, ++end) line[end % ROOM][0] = split_s ? to : parts[k], line[end % ROOM][1] = split_s ? parts[k] : from;
    }
    if (begin == end) return;
    const int at = atomicAdd(tally + QUEUE + round + 1, end - begin);
    for (int k = 0; k < end - begin && at + k < queue_room; ++k) next[2 * (at + k)] = line[(begin + k) % ROOM][0], next[2 * (at + k) + 1] = line[(begin + k) % ROOM][1];
}

// Sixteen places of a node (patch * CELLS + cell) that it shows in a direction: of its patches those at the middles of the sixteenths of the area shown there, one after the other; on a patch the cells that are seen, each as good as the next.
// -1: the node shows nothing
FN int bit_of(unsigned bits, int k) {           // the k-th bit that is set
    for (; k > 0; --k) bits &= bits - 1;
    return __ffs(int(bits)) - 1;
}
#if LINK_SEGMENTS == 16
FN void aimed(const Clusters &c, int node, int way, int *to) {
    const int D = c.T * c.T, rows = c.size[node];
    const Four f = unpacked(way, c.T);
    int texel = f.k[0], next = 0;
    float best = -1, sum = 0;
    for (int k = 0; k < 4; ++k) {
        const float a = f.w[k] * c.shows[size_t(node) * D + f.k[k]];
        if (a > best) best = a, texel = f.k[k];
    }
    const float all = c.shows[size_t(node) * D + texel];
    const size_t first = row_at(c, node, texel, 0);
    int last = -1;
    for (int r = 0; r < rows && next < SEGMENTS && all > 0; ++r) {
        const float one = c.seen[first + r];
        if (!(one > 0)) continue;
        const unsigned cells = c.cells[first + r];
        const int p = c.patch[c.begin[node] + r], many = __popc(cells);
        for (float want; next < SEGMENTS && (want = (next + .5f) / SEGMENTS * all) <= sum + one; ++next) to[next] = last = p * CELLS + bit_of(cells, between(int((want - sum) / one * many), 0, many - 1));
        if (last < 0) last = p * CELLS + bit_of(cells, 0);
        sum += one;
    }
    for (; next < SEGMENTS; ++next) to[next] = last;
}

FN int partner(int k) { return SEGMENTS + (7 * k + 3) % SEGMENTS; }     // the segment from the k-th place of the one node ends at this one of the other
#else
// More than sixteen: SHARES places in every sixteenth of the area shown, at equal steps, of which one is the middle (the place of the default; SHARES is even, so another one is the sixteenth's lower edge). Segment
// share * 16 + k is the place of that share in the k-th sixteenth, and the shares are numbered so that those of a coarser set come first: the middle, the edge, the quarters, the eighths, ..
FN int share_of(int i) {                        // of the i-th place of a sixteenth, in the order of the area
    if (i == SHARES / 2) return 0;
    if (i == 0) return 1;
    const int low = __ffs(i) - 1, level = (__ffs(SHARES) - 1) - low;
    return (1 << (level - 1)) + ((i >> low) - 1) / 2;
}
FN void aimed(const Clusters &c, int node, int way, int *to) {
    const int D = c.T * c.T, rows = c.size[node];
    const Four f = unpacked(way, c.T);
    int texel = f.k[0], next = 0;
    float best = -1, sum = 0;
    for (int k = 0; k < 4; ++k) {
        const float a = f.w[k] * c.shows[size_t(node) * D + f.k[k]];
        if (a > best) best = a, texel = f.k[k];
    }
    const float all = c.shows[size_t(node) * D + texel];
    const size_t first = row_at(c, node, texel, 0);
    int last = -1, last_middle = -1;            // (what the segments take for which no place is left: the sixteen as in the default, which knows of them alone)
    for (int r = 0; r < rows && next < SEGMENTS && all > 0; ++r) {
        const float one = c.seen[first + r];
        if (!(one > 0)) continue;
        const unsigned cells = c.cells[first + r];
        const int p = c.patch[c.begin[node] + r], many = __popc(cells);
        for (float want; next < SEGMENTS && (want = float(next) / SEGMENTS * all) <= sum + one; ++next) {
            const int share = share_of(next % SHARES);
            to[share * CELLS + next / SHARES] = last = p * CELLS + bit_of(cells, between(int((want - sum) / one * many), 0, many - 1));
            if (!share) last_middle = last;
        }
        if (last < 0) last = p * CELLS + bit_of(cells, 0);
        if (last_middle < 0) last_middle = p * CELLS + bit_of(cells, 0);
        sum += one;
    }
    for (; next < SEGMENTS; ++next) { const int share = share_of(next % SHARES); to[share * CELLS + next / SHARES] = share ? last : last_middle; }
}

// the segment from a place of the one node ends at this one of the other: the sixteenths as in the default, the shares each at another one of those that came with it (the middle; the edge; the two quarters; the four
// eighths; ..: an odd factor within each of these groups is one to one), so that the segments of a coarser set are among themselves the same in every finer one
FN int partner(int k) {
    const int at = k % CELLS, share = k / CELLS, first = share ? 1 << (31 - __clz(share)) : 0, many = share ? first : 1;
    return SEGMENTS + (first + (share - first) * (2 * at + 1) % many) * CELLS + (7 * at + 3) % CELLS;
}
#endif
FN int number(unsigned half) {                  // of a link's BITS: how many segments one half of them names
#if LINK_SEGMENTS == 16
    return __popc(half);
#else
    return int(half);
#endif
}
#if LINK_SEGMENTS > 16
FN bool named(const unsigned *bits, int k) { return bits[k >> 5] >> (k & 31) & 1; }
#endif

// Where the segments of links end: spots [n, 2, SEGMENTS]. The links from ``first`` on, tally[MADE] of them
KERNEL aim(unsigned n, Clusters c, const int *links, int first, const int *tally, int *spots) {
    LANE(n);
    if (int(lane) >= tally[MADE]) return;
    const int *l = links + (size_t(first) + lane) * LINK;
    int *to = spots + size_t(lane) * 2 * SEGMENTS;
    aimed(c, l[TO], l[WAY_TO], to), aimed(c, l[FROM], l[WAY_FROM], to + SEGMENTS);
}
// The same for links that stand, all of them, once: it is a matter of the two nodes at rest
KERNEL aim_stood(unsigned n, Clusters c, const int *links, int first, int *spots) {
    LANE(n);
    const size_t k = size_t(first) + lane;
    const int *l = links + k * LINK;
    int *to = spots + k * 2 * SEGMENTS;
    aimed(c, l[TO], l[WAY_TO], to), aimed(c, l[FROM], l[WAY_FROM], to + SEGMENTS);
}
// Of the links ``list`` those of which a segment that passes what stands meets the box of a moving shape are asked again: some [..]: their numbers, with the segments that do in SPARE. spots: of every link that stands
// masks: null with sixteen segments, else [links, 3, WORDS] (see WORDS): the segments are asked there, and l[SPARE] is not used
KERNEL aim_again(unsigned n, Clusters c, const int *kind, int *links, const int *list, Bodies m, int *tally, const int *spots, int *some, unsigned *masks) {
    LANE(n);
    if (int(lane) >= tally[OPEN]) return;
    int *l = links + size_t(list[lane]) * LINK;
    const int *to = spots + size_t(list[lane]) * 2 * SEGMENTS;
#if LINK_SEGMENTS == 16
    unsigned ask = 0;
    for (int k = 0; k < SEGMENTS; ++k) {
        if (!(l[BITS] >> k & 1)) continue;
        const vec from = read(c.cell + size_t(to[k]) * 9), way = read(c.cell + size_t(to[partner(k)]) * 9) - from;
        const float far = norm(way);
        if (on_its_way(m, kind[l[TO]], from, 1 / most(far, 1e-12f) * way, far)) ask |= 1u << k;
    }
    l[SPARE] = int(ask);
    if (ask) some[atomicAdd(tally + ASKED, 1)] = list[lane];
#else
    unsigned *mine = masks + size_t(list[lane]) * 3 * WORDS, any = 0;
    for (int w = 0; w < WORDS; ++w) mine[2 * WORDS + w] = 0;
    for (int k = 0; k < SEGMENTS; ++k) {
        if (!named(mine + WORDS, k)) continue;
        const vec from = read(c.cell + size_t(to[k]) * 9), way = read(c.cell + size_t(to[partner(k)]) * 9) - from;
        const float far = norm(way);
        if (on_its_way(m, kind[l[TO]], from, 1 / most(far, 1e-12f) * way, far)) mine[2 * WORDS + (k >> 5)] |= 1u << (k & 31), any = 1;
    }
    if (any) some[atomicAdd(tally + ASKED, 1)] = list[lane];
#endif
}

// Whom a ray asks that starts on a patch: everything; the body that the patch belongs to; everything but this body. kind [patches]: the bit of that body, 0 where nothing is kept for it (KernelScene.kinds)
enum { EVERYTHING, OWN, OTHERS };
FN int kinds_of(int whom, int own) { return whom == EVERYTHING ? 255 : whom == OWN ? own : 255 & ~own; }

// The rays of the links, from spot to spot: those count whose ends face each other. (Where another surface lies on a spot, it stops what comes and goes there)
// masks: null, or with more than sixteen segments [links from ``first`` on, 3, WORDS] (see WORDS), which are written. partial (more than sixteen): the segments after the first sixteen are asked only of a link
// that these see in part (some pass, some do not); any other link is what its sixteen say
KERNEL see(unsigned n, Scene scene, Clusters c, const int *kind, int *links, int first, const int *tally, const int *spots, float lift, int whom, unsigned *masks, int partial) {
    LANE(n);
    if (int(lane) >= tally[MADE]) return;
    int *l = links + (size_t(first) + lane) * LINK;
    const int *at = spots + size_t(lane) * 2 * SEGMENTS, kinds = kinds_of(whom, kind[l[TO]]);
#if LINK_SEGMENTS == 16
    unsigned counts = 0, pass = 0;
    for (int k = 0; k < SEGMENTS; ++k) {
        const int a = at[k], b = at[partner(k)];
        if (a < 0 || b < 0) continue;
        const float *x = c.cell + size_t(a) * 9, *y = c.cell + size_t(b) * 9;
        const vec from = read(x), way = read(y) - from;
        const float far = norm(way);
        const vec d = 1 / most(far, 1e-12f) * way;
        if (!(dot(d, read(x + 3)) > 1e-6f) || !(-dot(d, read(y + 3)) > 1e-6f)) continue;
        counts |= 1u << k;
        const bool close = far <= 2 * lift;                                 // (nothing can be between: a ray that asks nothing. Without a ray there, after segments with one, the launch never came back: RTX 3090, driver 550.54, a link of BMW27)
        if (passes(scene.world, from, d, lift, close ? 2 * lift : far - lift, close ? 0 : kinds)) pass |= 1u << k;
    }
    l[BITS] = int(counts << 16 | pass);
    l[COEF] = __float_as_int(counts ? __int_as_float(l[REACH]) * __popc(pass) / __popc(counts) : 0.f);
#else
    unsigned counts[WORDS] = {}, pass[WORDS] = {};
    int counted = 0, passed = 0;
    for (int k = 0; k < SEGMENTS; ++k) {
        if (partial && k == CELLS && (passed == 0 || passed == counted)) break;
        const int a = at[k], b = at[partner(k)];
        if (a < 0 || b < 0) continue;
        const float *x = c.cell + size_t(a) * 9, *y = c.cell + size_t(b) * 9;
        const vec from = read(x), way = read(y) - from;
        const float far = norm(way);
        const vec d = 1 / most(far, 1e-12f) * way;
        if (!(dot(d, read(x + 3)) > 1e-6f) || !(-dot(d, read(y + 3)) > 1e-6f)) continue;
        counts[k >> 5] |= 1u << (k & 31), ++counted;
        const bool close = far <= 2 * lift;                                 // (as above)
        if (passes(scene.world, from, d, lift, close ? 2 * lift : far - lift, close ? 0 : kinds)) pass[k >> 5] |= 1u << (k & 31), ++passed;
    }
    l[BITS] = int(unsigned(counted) << 16 | unsigned(passed));
    l[COEF] = __float_as_int(counted ? __int_as_float(l[REACH]) * passed / counted : 0.f);
    if (masks) {
        unsigned *mine = masks + size_t(lane) * 3 * WORDS;
        for (int w = 0; w < WORDS; ++w) mine[w] = counts[w], mine[WORDS + w] = pass[w], mine[2 * WORDS + w] = 0;
    }
#endif
}
// Outlook.free of the patches ``some``, a lane for each of them and each texel: rays from its cells past its own body, into directions all around the texel
KERNEL looks_out(unsigned n, Scene scene, Clusters c, const int *kind, const int *some, float lift, unsigned *out) {
    LANE(n);
    const int D = c.T * c.T, p = some[lane / D], k = lane % D, rays = 12;
    const vec d = from_rest(c, c.surface[p], direction(k / c.T, k % c.T, c.T)), side = tracer::unit(fabs(d.x) > real(.7) ? cross(d, vec{0, 1, 0}) : cross(d, vec{1, 0, 0})), up = cross(d, side);
    for (int s = 0; s < rays * CELLS; ++s) {                                // (cell after cell a direction each, from the middle outwards)
        const float *x = c.cell + (size_t(p) * CELLS + s % CELLS) * 9;
        const float r = SPREAD * sqrtf((s + .5f) / (rays * CELLS)), turn = 2.39996323f * s;
        const vec way = tracer::unit(d + r * cosf(turn) * side + r * sinf(turn) * up);
        if (dot(way, read(x + 3)) > 1e-6f && passes(scene.world, read(x), way, lift, tracer::FAR, kind[p])) {
            atomicOr(out + size_t(p) * (D / 32) + k / 32, 1u << (k % 32));
            return;
        }
    }
}
// Links of which it is known what stands in their way: what the moving shapes take of them comes on top of it for now, and is not kept
KERNEL see_again(unsigned n, Scene scene, Clusters c, const int *kind, int *links, const int *some, const int *tally, const int *spots, float lift, const unsigned *masks) {
    LANE(n);
    if (int(lane) >= tally[ASKED]) return;
    int *l = links + size_t(some[lane]) * LINK;
    const int *at = spots + size_t(some[lane]) * 2 * SEGMENTS, kinds = kinds_of(OTHERS, kind[l[TO]]);
#if LINK_SEGMENTS == 16
    const unsigned counts = unsigned(l[BITS]) >> 16, ask = l[SPARE];
    unsigned pass = l[BITS] & 0xffff;
    for (int k = 0; k < SEGMENTS; ++k) {
        if (!(ask >> k & 1)) continue;
        const vec from = read(c.cell + size_t(at[k]) * 9), way = read(c.cell + size_t(at[partner(k)]) * 9) - from;
        const float far = norm(way);
        const bool close = far <= 2 * lift;                                 // (as in ``see``)
        if (!passes(scene.world, from, 1 / most(far, 1e-12f) * way, lift, close ? 2 * lift : far - lift, close ? 0 : kinds)) pass &= ~(1u << k);
    }
    l[COEF] = __float_as_int(__int_as_float(l[REACH]) * __popc(pass) / most(__popc(counts), 1));
#else
    const unsigned *mine = masks + size_t(some[lane]) * 3 * WORDS;
    int passed = int(unsigned(l[BITS]) & 0xffff);
    for (int k = 0; k < SEGMENTS; ++k) {
        if (!named(mine + 2 * WORDS, k)) continue;
        const vec from = read(c.cell + size_t(at[k]) * 9), way = read(c.cell + size_t(at[partner(k)]) * 9) - from;
        const float far = norm(way);
        const bool close = far <= 2 * lift;                                 // (as in ``see``)
        if (!passes(scene.world, from, 1 / most(far, 1e-12f) * way, lift, close ? 2 * lift : far - lift, close ? 0 : kinds)) --passed;
    }
    l[COEF] = __float_as_int(__int_as_float(l[REACH]) * passed / most(int(unsigned(l[BITS]) >> 16), 1));
#endif
}

// The links between what stands: each passes what it passes with nothing but these shapes there, unless the way between its two balls meets the box of a shape that moves (boxes [movers, 6], least and largest): those are listed
FN bool meets_box(const float *a, const float *b, const float *box) {
    float near = 0, far = 1;
    for (int k = 0; k < 3; ++k) {
        const float x = a[k] - .5f * (box[k] + box[k + 3]), H = a[3] + .5f * (box[k + 3] - box[k]), d = b[k] - a[k], g = b[3] - a[3];
        const float p[2] = {d - g, -d - g}, q[2] = {H - x, H + x};          // t p <= q, both: the balls' centres are no farther from the box's than the half sizes together
        for (int s = 0; s < 2; ++s) {
            if (p[s] > 0) far = least(far, q[s] / p[s]);
            else if (p[s] < 0) near = most(near, q[s] / p[s]);
            else if (q[s] < 0) return false;
        }
    }
    return near <= far;
}
KERNEL review(unsigned n, Clusters c, const int *kind, int *links, Bodies m, int *list, int *tally) {
    LANE(n);
    int *l = links + size_t(lane) * LINK;
    const unsigned bits = l[BITS];
    l[COEF] = __float_as_int(bits >> 16 ? __int_as_float(l[REACH]) * number(bits & 0xffff) / number(bits >> 16) : 0.f);
    const float *a = c.ball + 4 * size_t(l[TO]), *b = c.ball + 4 * size_t(l[FROM]);
    for (int k = 0, own = kind[l[TO]], many = beside(m, own); k < many; ++k)
        if (m.kind[k] != own && meets_box(a, b, m.boxes + 6 * k)) {
            list[atomicAdd(tally + OPEN, 1)] = lane;
            return;
        }
}

// The nodes that a link leaves, or arrives at (used [2, N])
KERNEL mark(unsigned n, const int *links, int nodes, bool *used) {
    LANE(n);
    const int *l = links + size_t(lane) * LINK;
    if (__int_as_float(l[COEF]) > 0) used[l[TO]] = true, used[nodes + l[FROM]] = true;
}

// Those links alone that let anything pass, side by side
KERNEL kept(unsigned n, const int *links, int *keep) {
    LANE(n);
    keep[lane] = (links[size_t(lane) * LINK + BITS] & 0xffff) != 0;
}
KERNEL gather_links(unsigned n, const int *links, const int *keep, const int *place, int *to) {
    LANE(n);
    if (!keep[lane]) return;
    for (int k = 0; k < LINK; ++k) to[size_t(place[lane] - 1) * LINK + k] = links[size_t(lane) * LINK + k];
}

// ------------------------------------------------------------------------------------------------- near: the rays
// The rays of a patch: one from each of its 4 x 4 cells in every direction bin, in the frame of the cell. The bin has 4 x 4 places of equal projected solid angle; its sixteen rays take one each, and a cell takes another one in every bin
struct Rays {
    int P, nz, nphi;
    const int *kind;                    // [patches]: as above
};
// .. and with more than sixteen rays a bin (PER_BIN) a cell sends TURNS of them, ray turn * CELLS + cell, each into another place of the bin: the first as in the default, the next three two places further along one
// axis, the other, and both; then the rest. In every turn the sixteen cells take the sixteen places
FN int place_in_bin(int bin, int ray) {
    const int cell = ray % CELLS, turn = ray / CELLS, place = (7 * cell + 3 + 5 * bin) % CELLS;
    return ((place / 4 + 2 * (turn & 1) + (turn >> 2 & 1)) & 3) * 4 + ((place % 4 + 2 * (turn >> 1 & 1) + (turn >> 3 & 1)) & 3);
}
FN vec ray(const Rays &q, const float *cell, int bin, int place) {
    const int ring = bin / q.nphi, sector = bin % q.nphi;
    const float z0 = float(ring) / q.nz, z1 = float(ring + 1) / q.nz, z = sqrtf(z0 * z0 + (place / 4 + .5f) / 4 * (z1 * z1 - z0 * z0)), s = sqrtf(most(1 - z * z, 0.f));
    const float turn = (sector + (place % 4 + .5f) / 4) / q.nphi * 2 * NEAR_PI - NEAR_PI;
    const vec n = read(cell + 3), t = read(cell + 6), b = cross(n, t);
    return s * cosf(turn) * t + s * sinf(turn) * b + z * n;
}
FN int eighth(double x) { return between(int(x * 256), 0, 255); }

// The patches with a moving shape in their reach, now or at the update before (near [patches], many [1] of them): around [patches, boxes]: how far from the middle of a patch the shape in each of the boxes matters (below zero: never)
KERNEL reached(unsigned n, Clusters c, const float *around, Bodies m, unsigned char *now, int *near, int *many) {
    LANE(n);
    const float *a = c.ball + 4 * size_t(lane), *reach = around + size_t(lane) * m.count;
    const bool before = now[lane];
    bool is = false;
    for (int k = 0; k < m.count && !is; ++k) {
        if (!(reach[k] >= 0)) continue;
        float gap = 0;
        for (int j = 0; j < 3; ++j) { const float d = fmaxf(fmaxf(m.boxes[6 * k + j] - a[j], a[j] - m.boxes[6 * k + 3 + j]), 0.f); gap += d * d; }
        is = sqrtf(gap) <= reach[k];
    }
    now[lane] = is;
    if (is || before) near[atomicAdd(many, 1)] = lane;
}
// The rays of the patches ``near``, which stand: those whose way meets the box of a moving shape before it ends, or gets as far from the patch as anything near can be (reach), are listed. The others end as they end without these shapes
KERNEL pick(unsigned n, Clusters c, Rays q, const int *near, const float *reach, Bodies m, const int *stands, const float *before, int *hits, int *list, int *tally) {
    LANE(n);
    const int all = q.nz * q.nphi * PER_BIN, k = lane % all, bin = k / PER_BIN, cell = k % CELLS;
    if (int(lane / all) >= tally[NEAR]) return;
    const int p = near[lane / all];
    const size_t at = size_t(p) * all + k;
    const float *x = c.cell + (size_t(p) * CELLS + cell) * 9;
    if (on_its_way(m, q.kind[p], read(x), ray(q, x, bin, place_in_bin(bin, k % PER_BIN)), least(before[at], reach[p]))) list[atomicAdd(tally + LOOKED, 1)] = int(at);
    else hits[2 * at] = stands[2 * at], hits[2 * at + 1] = stands[2 * at + 1];
}

// What the rays of the patches ``some`` meet first, or the rays ``list`` (tally[LOOKED] of them): met [n, 4]: how far, the triangle (-1: nothing), and the weights of two corners. before: null, or how far
// the rays get with the shapes that stand: they then ask what lies before that. (Which patch that is ``place`` finds out: in a kernel with rays all that is computed beside them costs several times its price elsewhere)
KERNEL look(unsigned n, Scene scene, Clusters c, Rays q, const int *some, const int *list, const int *tally, int whom, float lift, const float *before, float *met) {
    LANE(n);
    if (list && int(lane) >= tally[LOOKED]) return;
    const int all = q.nz * q.nphi * PER_BIN, at = list ? list[lane] : some[lane / all] * all + int(lane % all), p = at / all, bin = at % all / PER_BIN, cell = at % CELLS;
    const float *x = c.cell + (size_t(p) * CELLS + cell) * 9;
    const Hit hit = nearest(scene.world, read(x), ray(q, x, bin, place_in_bin(bin, at % PER_BIN)), lift, before ? before[at] : tracer::FAR, kinds_of(whom, q.kind[p]));
    float *to = met + 4 * size_t(lane);
    to[0] = float(hit.t), to[1] = __int_as_float(hit.prim), to[2] = float(hit.u), to[3] = float(hit.v);
}

// Which patch a triangle of the scene belongs to where, found once, at samples over the weights of two of its corners: the third one lies between its two shorter edges, so that a needle has few. A sample names the patch
// and the place on it (16, 8, 8 bits), for the two sides of the triangle; -1: no patch of a surface. (An address by the charts themselves goes through their tables for every hit: 1 ms for 0.4 M of them, Dining Room)
struct Places { const int *first, *grid, *of; };        // of a triangle: the first of its samples; their numbers along the two edges and the corner between these (12, 12, 2 bits); of the samples [.., 2]
FN int sample(const Places &w, const Hit &hit, bool behind) {
    const int g = w.grid[hit.prim], m = g & 0xfff, k = g >> 12 & 0xfff, corner = g >> 24;
    const float weight[3] = {float(1 - hit.u - hit.v), float(hit.u), float(hit.v)};
    const int i = between(int(weight[(corner + 1) % 3] * m), 0, m - 1), j = between(int(weight[(corner + 2) % 3] * k), 0, k - 1);
    return w.of[2 * (size_t(w.first[hit.prim]) + i * k + j) + behind];
}
KERNEL survey(unsigned n, Scene scene, MeshCharts charts, Places w, const int *triangle, int *of) {
    LANE(n);
    const int prim = triangle[lane], g = w.grid[prim], m = g & 0xfff, k = g >> 12 & 0xfff, corner = g >> 24, number = int(lane) - w.first[prim];
    float a = (number / k + .5f) / m, b = (number % k + .5f) / k;
    of[2 * size_t(lane)] = of[2 * size_t(lane) + 1] = -1;
    if (a - .5f / m + b - .5f / k >= 1) return;                             // (outside of the triangle; of a sample on its edge a place inside)
    const float over = a + b - 1 + 1e-4f;
    if (over > 0) a = most(a - over / 2, 0.f), b = most(b - over / 2, 0.f);
    float weight[3];
    weight[corner] = 1 - a - b, weight[(corner + 1) % 3] = a, weight[(corner + 2) % 3] = b;
    const tracer::Surface s = tracer::surface(scene, {0, 0, prim, weight[1], weight[2]});
    if (s.surface < 0) return;
    for (int back = 0; back < 2; ++back) {
        const vec up = (back ? -1_r : 1_r) * s.ng;
        atlas::Address x;
        if (atlas::located(charts, s.surface, s.prim, atlas::D3{s.p.x, s.p.y, s.p.z}, atlas::D3{up.x, up.y, up.z}, x) && x.cosine > 1e-6)
            of[2 * size_t(lane) + back] = int(unsigned(x.patch) << 16 | eighth(x.q[0]) << 8 | eighth(x.q[1]));
    }
}

// .. as patches: hits [P, bins, PER_BIN, 2]: the patch and the place on it (16, 8, 8 bits), the direction bin of that patch and the place in it (8, 8, 8 bits); the first number -1: nothing that is a surface. away [P, bins, PER_BIN]: how far a ray gets.
// stands: null, or the hits of the shapes that stand, for the rays that met nothing before them
KERNEL place(unsigned n, Scene scene, Places w, Clusters c, Rays q, const int *some, const int *list, const int *tally, const float *met, const int *stands, int *hits, float *away) {
    LANE(n);
    if (list && int(lane) >= tally[LOOKED]) return;
    const int all = q.nz * q.nphi * PER_BIN;
    const size_t at = list ? size_t(list[lane]) : size_t(some[lane / all]) * all + lane % all;
    const float *m = met + 4 * size_t(lane);
    const Hit hit = {m[0], 0, __float_as_int(m[1]), m[2], m[3]};
    int first = -1, second = 0;
    if (hit.prim >= 0) {
        const int bin = at % all / PER_BIN, cell = at % CELLS;
        const vec d = ray(q, c.cell + (at / all * CELLS + cell) * 9, bin, place_in_bin(bin, int(at % PER_BIN)));
        first = sample(w, hit, dot(d, tracer::surface(scene, hit).ng) > 0);
        if (first != -1) {                                                  // the way back in the bins of that patch, in the frame of the cell that was hit
            const float *x = c.cell + (size_t(unsigned(first) >> 16) * CELLS + (first >> 14 & 3) * 4 + (first >> 6 & 3)) * 9;
            const vec up = read(x + 3), t = read(x + 6), b = cross(up, t);
            const float z = -dot(d, up), turn = (atan2f(-dot(d, b), -dot(d, t)) + NEAR_PI) / (2 * NEAR_PI) * q.nphi;
            if (z > 1e-6f) {
                const int ring = between(int(z * q.nz), 0, q.nz - 1), sector = between(int(floorf(turn)), 0, q.nphi - 1);
                const float low = float(ring) / q.nz, high = float(ring + 1) / q.nz;
                second = (ring * q.nphi + sector) << 16 | eighth((z * z - low * low) / (high * high - low * low)) << 8 | eighth(turn - sector);
            } else first = -1;
        }
    } else if (stands) first = stands[2 * at], second = stands[2 * at + 1];
    hits[2 * at] = first, hits[2 * at + 1] = second;
    if (away) away[at] = hit.prim >= 0 ? float(hit.t) : tracer::FAR;
}

// What the sixteen rays of a bin found close by, patch by patch. clear: the cells whose ray went past everything that is near: what comes from far away reaches these
#if BIN_RAYS == 16
struct Found { int patch; unsigned cells; };
FN int found(const Clusters &c, const Rule &u, const int *hits, int p, unsigned open, Found (&g)[PER_BIN], unsigned *clear = nullptr) {
    int many = 0;
    if (clear) *clear = open;
    for (int k = 0; k < PER_BIN; ++k) {
        const int first = hits[2 * k];
        if (first == -1 || !(open >> k & 1)) continue;
        const int s = unsigned(first) >> 16;
        int j = 0;
        while (j < many && g[j].patch != s) ++j;
        if (j == many) g[many++] = {s, 0};
        g[j].cells |= 1u << k;
    }
    int left = 0;
    for (int j = 0; j < many; ++j) {
        const bool own = g[j].patch == p, near = own || !far_apart(c, u, p, g[j].patch);
        if (near && clear) *clear &= ~g[j].cells;
        if (near && !own) g[left++] = g[j];
    }
    return left;
}
#else
// With TURNS rays a cell: how many of each cell's rays end on the patch (rays); a cell is clear if fewer than half of its rays end on something near (with one ray a cell this is the default's rule)
struct Found { int patch; unsigned cells; unsigned char rays[CELLS]; };
FN int found(const Clusters &c, const Rule &u, const int *hits, int p, unsigned open, Found (&g)[PER_BIN], unsigned *clear = nullptr) {
    int many = 0;
    for (int k = 0; k < PER_BIN; ++k) {
        const int first = hits[2 * k], cell = k % CELLS;
        if (first == -1 || !(open >> cell & 1)) continue;
        const int s = unsigned(first) >> 16;
        int j = 0;
        while (j < many && g[j].patch != s) ++j;
        if (j == many) { g[many].patch = s, g[many].cells = 0; for (int i = 0; i < CELLS; ++i) g[many].rays[i] = 0; ++many; }
        g[j].cells |= 1u << cell, ++g[j].rays[cell];
    }
    int left = 0, stopped[CELLS] = {};
    for (int j = 0; j < many; ++j) {
        const bool own = g[j].patch == p, near = own || !far_apart(c, u, p, g[j].patch);
        if (near) for (int i = 0; i < CELLS; ++i) stopped[i] += g[j].rays[i];
        if (near && !own) g[left++] = g[j];
    }
    if (clear) {
        *clear = open;
        for (int i = 0; i < CELLS; ++i) if (2 * stopped[i] >= TURNS) *clear &= ~(1u << i);
    }
    return left;
}
#endif
// clear [NP, NB]: see found; and the cells whose middle is covered, but not all of them (bare: see uncovered), as one beside them sees past what is near; other [NP]: set where a patch has a row there that is not what it was
KERNEL count(unsigned n, Clusters c, Rule u, Rays q, const int *hits, const int *open, const float *bare, int *counts, int *clear, bool *other) {
    LANE(n);
    const int NB = q.nz * q.nphi, p = lane / NB;
    Found g[PER_BIN];
    unsigned cells;
    counts[lane] = found(c, u, hits + size_t(lane) * PER_BIN * 2, p, open[p], g, &cells);
    if (bare && open[p] != 0xffff) {
        const unsigned right = cells & 0x7777, beside = (right << 1 | (cells & 0xeeee) >> 1 | cells << 4 | cells >> 4) & 0xffff & ~unsigned(open[p]);
        for (int k = 0; k < CELLS; ++k) if ((beside >> k & 1) && bare[p * CELLS + k] > 0) cells |= 1u << k;
    }
    if (clear[lane] != int(cells)) clear[lane] = int(cells), other[p] = true;
}

// .. as entries (links_kernels.COLUMNS): the share of the bin, by the area of the cells that see the patch; on the sender the mean place that they see, and the direction of the ray that ends closest to it. ends: how many entries there are up to and with
// each bin. fans: which cells see it
// Light lands on the bare part of a cell. A cell that is covered more than half sends no ray (its middle can lie under what covers it): those beside it that do stand for its bare part, in equal shares.
struct Bare {
    float own[CELLS], given[CELLS];                                         // what of its own cell a segment counts for, and what it counts for of each cell beside it that sends none (in cells)
    unsigned open;
    bool whole;
    FN Bare(const float *bare, unsigned open_) : open(open_), whole(!bare || open_ == 0xffff) {
        for (int k = 0; k < CELLS; ++k) {
            own[k] = bare ? bare[k] : 1.f, given[k] = 0;
            if (open >> k & 1) continue;
            const int beside = __popc(near(k) & open);
            own[k] = 0, given[k] = beside ? bare[k] / beside : 0.f;
        }
    }
    FN static unsigned near(int k) { return (k & 3 ? 1u << (k - 1) : 0u) | ((k & 3) < 3 ? 1u << (k + 1) : 0u) | (k > 3 ? 1u << (k - 4) : 0u) | (k < 12 ? 1u << (k + 4) : 0u); }
    FN float takes(int k, unsigned cells) const { return open >> k & 1 ? (cells >> k & 1 ? own[k] : 0.f) : given[k] * __popc(near(k) & cells); }      // the part of cell k that these segments light
#if BIN_RAYS > 16
    FN float takes(int k, const unsigned char *rays) const {                // .. with TURNS rays a cell: by the share of each cell's rays
        if (open >> k & 1) return own[k] * rays[k] / TURNS;
        int all = 0;
        for (unsigned left = near(k) & open; left; left &= left - 1) all += rays[__ffs(int(left)) - 1];
        return given[k] * all / TURNS;
    }
#endif
};
KERNEL tell(unsigned n, Clusters c, Rule u, Rays q, const int *hits, const int *open, const float *bare, const int *ends, int room, int *entries, int *fans) {
    LANE(n);
    const int NB = q.nz * q.nphi, p = lane / NB, bin = lane % NB;
    const int *mine = hits + size_t(lane) * PER_BIN * 2;
    Found g[PER_BIN];
    const int many = found(c, u, mine, p, open[p], g), first = ends[lane] - many;
    if (!many) return;
    const Bare part(bare ? bare + size_t(p) * CELLS : nullptr, unsigned(open[p]) & 0xffff);
    for (int j = 0; j < many && first + j < room; ++j) {                     // (the host sees that the room is too little)
        float w = 0, a = 0, b = 0;
        int zl = 3, zh = 0, pl = 3, ph = 0;
#if BIN_RAYS == 16
        for (int k = 0; k < PER_BIN; ++k) {
            if (!(g[j].cells >> k & 1)) continue;
            float s = c.share[p * CELLS + k] * part.own[k];
            if (!part.whole) for (unsigned left = Bare::near(k) & ~part.open & 0xffff; left; left &= left - 1) { const int o = __ffs(int(left)) - 1; s += c.share[p * CELLS + o] * part.given[o]; }
            const int place = place_in_bin(bin, k);
            w += s, a += s * (unsigned(mine[2 * k]) >> 8 & 255), b += s * (mine[2 * k] & 255);
            zl = least(zl, place / 4), zh = most(zh, place / 4), pl = least(pl, place % 4), ph = most(ph, place % 4);
        }
        a /= most(w, 1e-30f), b /= most(w, 1e-30f);
        int way = 0;
        float best = 1e30f;
        for (int k = 0; k < PER_BIN; ++k) {
            if (!(g[j].cells >> k & 1)) continue;
            const float x = (unsigned(mine[2 * k]) >> 8 & 255) - a, y = (mine[2 * k] & 255) - b;
            if (x * x + y * y < best) best = x * x + y * y, way = mine[2 * k + 1];
        }
#else
        // (every ray that ends on the patch counts for its cell's part of the bin: one of TURNS)
        const auto ends_there = [&](int k) { return mine[2 * k] != -1 && (part.open >> (k % CELLS) & 1) && int(unsigned(mine[2 * k]) >> 16) == g[j].patch; };
        for (int k = 0; k < PER_BIN; ++k) {
            if (!ends_there(k)) continue;
            const int cell = k % CELLS;
            float s = c.share[p * CELLS + cell] * part.own[cell];
            if (!part.whole) for (unsigned left = Bare::near(cell) & ~part.open & 0xffff; left; left &= left - 1) { const int o = __ffs(int(left)) - 1; s += c.share[p * CELLS + o] * part.given[o]; }
            s /= TURNS;
            const int place = place_in_bin(bin, k);
            w += s, a += s * (unsigned(mine[2 * k]) >> 8 & 255), b += s * (mine[2 * k] & 255);
            zl = least(zl, place / 4), zh = most(zh, place / 4), pl = least(pl, place % 4), ph = most(ph, place % 4);
        }
        a /= most(w, 1e-30f), b /= most(w, 1e-30f);
        int way = 0;
        float best = 1e30f;
        for (int k = 0; k < PER_BIN; ++k) {
            if (!ends_there(k)) continue;
            const float x = (unsigned(mine[2 * k]) >> 8 & 255) - a, y = (mine[2 * k] & 255) - b;
            if (x * x + y * y < best) best = x * x + y * y, way = mine[2 * k + 1];
        }
#endif
        int *e = entries + size_t(first + j) * WIDTH, *f = fans + size_t(first + j) * 4;
        e[0] = lane, e[1] = g[j].patch * NB + (way >> 16), e[2] = 0, e[3] = 8 << 16 | int(a + .5f) << 8 | int(b + .5f), e[4] = -1;
        e[5] = __float_as_int(w), e[6] = __float_as_int((zl + zh + 1) / 8.f), e[7] = __float_as_int((zh - zl + 1) / 8.f), e[8] = __float_as_int((pl + ph + 1) / 8.f), e[9] = __float_as_int((ph - pl + 1) / 8.f);
        e[10] = __float_as_int(((way >> 8 & 255) + .5f) / 256), e[11] = __float_as_int(((way & 255) + .5f) / 256);
        for (int k = 0; k < 4; ++k) {
            unsigned row = 0;
#if BIN_RAYS == 16
            for (int i = 0; i < 4; ++i) row |= unsigned(255 * least(part.takes(4 * k + i, g[j].cells), 1.f) + .5f) << 8 * i;
#else
            for (int i = 0; i < 4; ++i) row |= unsigned(255 * least(part.takes(4 * k + i, g[j].rays), 1.f) + .5f) << 8 * i;
#endif
            f[k] = int(row);
        }
    }
}

// ------------------------------------------------------------------------------------------------- the share of its directions that every patch has filled by every other one, F [P, P] (receiver, sender)
KERNEL near_factors(unsigned n, const int *entries, int NB, int P, const float *projected, float *F) {
    LANE(n);
    const int *e = entries + size_t(lane) * WIDTH, r = e[0] / NB;
    if (e[0] < 0) return;
    atomicAdd(F + size_t(r) * P + e[1] / NB, projected[e[0] - r * NB] * __int_as_float(e[5]) / NEAR_PI);
}
// a link is dealt out to the patch that receives and each of those that send, by what they show
FN void share_out(const Clusters &c, const int *l, float coef, float *F) {
    const Four a = unpacked(l[WAY_TO], c.T), b = unpacked(l[WAY_FROM], c.T);
    const auto shows = [&](int node, int row, const Four &f) {
        float x = 0;
        for (int k = 0; k < 4; ++k) x += f.w[k] * c.seen[row_at(c, node, f.k[k], row)];
        return x;
    };
    const int p = l[TO];
    const float up = shows(p, 0, a) * coef / (c.area[p] * NEAR_PI);
    if (up == 0) return;
    for (int j = 0; j < c.size[l[FROM]]; ++j) {
        const float down = shows(l[FROM], j, b);
        if (down > 0) atomicAdd(F + size_t(p) * c.P + c.patch[c.begin[l[FROM]] + j], up * down);
    }
}

// Of every patch the cells (a bit each) more than half of which no other surface lies on, by the points of an exposure (coflo.transport.exposure): code [NP]: the row of a patch in e
// [rows, G, G], -1: nothing lies on it, -2: it is covered. out: zeros. bare [NP, CELLS]: the share of each cell on which none lies
KERNEL uncovered(unsigned n, const int *code, const bool *e, int G, int *out, float *bare) {
    LANE(n);
    const int p = lane / 16, k = lane % 16, row = code[p];
    int open = row != -2, all = 1;
    if (row >= 0) {
        open = all = 0;
        for (int i = (k / 4 * G + 3) / 4; i < G && i * 4 / G == k / 4; ++i) for (int j = (k % 4 * G + 3) / 4; j < G && j * 4 / G == k % 4; ++j)
            open += e[(size_t(row) * G + i) * G + j], ++all;
    }
    bare[lane] = float(open) / all;
    if (2 * open > all) atomicOr(out + p, 1 << k);
}

// What the light of a patch's links counts for in the cells that it can reach: a link passes by the share of its sixteen places that see each other, and what is near a cell, or lies on it, is in the way of that cell
// alone. The places are the middles of the cells that the patch shows. laid [patches, T T]: the area that it shows in a direction over that in its clear cells (clear [NP, NB], see found); where none is clear, the same
// with the cells of ``open``, below 0; 0: these are none either. Made for the patches at which a link arrives (used), where it does not hold any more (there)
KERNEL lay_out(unsigned n, Clusters c, const int *open, const int *clear, int NB, const bool *used, const bool *there, float *laid) {
    LANE(n);
    const int D = c.T * c.T, p = lane / D, texel = lane % D;
    if (!used[p] || there[p]) return;
    laid[lane] = 0;
    if (!(c.seen[lane] > 0)) return;            // (the rows of the patches by themselves are the first ones: row_at(c, p, texel, 0) is the lane)
    const int way = c.bins[lane], cells = c.cells[lane], free = open[p] & (way == -1 ? open[p] : clear[size_t(p) * NB + (unsigned(way) >> 24)]);
    if ((free & cells) == cells) { laid[lane] = 1; return; }
    float all = 0, some = 0, bare = 0;
    const vec d = from_rest(c, c.surface[p], direction(texel / c.T, texel % c.T, c.T));
    for (int k = 0; k < CELLS; ++k) {
        const float a = shown(c, p, cells, d, k);
        all += a;
        if (free >> k & 1) some += a;
        if (open[p] >> k & 1) bare += a;
    }
    laid[lane] = some > 0 ? all / some : bare > 0 ? -all / bare : 0;
}

// Rows that hold nothing, behind the count [1] that were written: their number ``which`` becomes ``value``. (Whoever goes through them has as many lanes as there may be rows, before the host knows
// how many there are.)
KERNEL close(unsigned n, const int *count, int width, int which, int value, int *rows) {
    LANE(n);
    if (int(lane) >= count[0]) rows[size_t(lane) * width + which] = value;
}

// What the links bring to the shares of the patches' directions: all of them; and, of links that stand, those that this update has reviewed (list, tally[OPEN] of them): what they bring now less what they bring
// when nothing that moves is in their way, the share of their segments that pass what stands (review)
KERNEL far_factors(unsigned n, Clusters c, const int *links, float *F) {
    LANE(n);
    const int *l = links + size_t(lane) * LINK;
    const float coef = __int_as_float(l[COEF]);
    if (coef > 0) share_out(c, l, coef, F);
}
KERNEL far_changes(unsigned n, Clusters c, const int *links, const int *list, const int *tally, float *F) {
    LANE(n);
    if (int(lane) >= tally[OPEN]) return;
    const int *l = links + size_t(list[lane]) * LINK;
    const unsigned bits = l[BITS];
    const float less = __int_as_float(l[COEF]) - (bits >> 16 ? __int_as_float(l[REACH]) * number(bits & 0xffff) / number(bits >> 16) : 0.f);
    if (less != 0) share_out(c, l, less, F);
}

// ------------------------------------------------------------------------------------------------- the same shares without the table of all pairs (cluster_relation.py, Pairs)
// Row after row of the patch that receives: for every place of F that something fills the patch that sends (col) and the share (val). A pair may stand there more than once: its shares add up, as they do in the table. The
// kernels above are asked twice: first how many places each row needs (count [P + 1], zeros before; for row r at r + 1: its sums from the front are where the rows begin), then for the places themselves (next [P]: where the
// next one of each row goes; none is written from ``room`` on, and who reads the rows stops there).
template <class Take> FN void each_share(const Clusters &c, const int *l, float coef, Take take) {          // (share_out, for whoever takes the shares)
    const Four a = unpacked(l[WAY_TO], c.T), b = unpacked(l[WAY_FROM], c.T);
    const auto shows = [&](int node, int row, const Four &f) {
        float x = 0;
        for (int k = 0; k < 4; ++k) x += f.w[k] * c.seen[row_at(c, node, f.k[k], row)];
        return x;
    };
    const int p = l[TO];
    const float up = shows(p, 0, a) * coef / (c.area[p] * NEAR_PI);
    if (up == 0) return;
    for (int j = 0; j < c.size[l[FROM]]; ++j) {
        const float down = shows(l[FROM], j, b);
        if (down > 0) take(c.patch[c.begin[l[FROM]] + j], up * down);
    }
}
// What a link brings. list: null: the links of these lanes, all that they bring (far_factors); else the links that this update has reviewed, what they bring more or less than with nothing in their way (far_changes). 0: nothing
FN float brought(const int *&l, unsigned lane, const int *links, const int *list, const int *tally) {
    if (!list) {
        l = links + size_t(lane) * LINK;
        const float coef = __int_as_float(l[COEF]);
        return coef > 0 ? coef : 0.f;
    }
    if (int(lane) >= tally[OPEN]) return 0;
    l = links + size_t(list[lane]) * LINK;
    const unsigned bits = l[BITS];
    return __int_as_float(l[COEF]) - (bits >> 16 ? __int_as_float(l[REACH]) * __popc(bits & 0xffff) / __popc(bits >> 16) : 0.f);
}
KERNEL near_pairs_count(unsigned n, const int *entries, int NB, int *count) {
    LANE(n);
    const int *e = entries + size_t(lane) * WIDTH;
    if (e[0] >= 0) atomicAdd(count + e[0] / NB + 1, 1);
}
KERNEL near_pairs(unsigned n, const int *entries, int NB, const float *projected, int *next, int room, unsigned short *col, float *val) {
    LANE(n);
    const int *e = entries + size_t(lane) * WIDTH, r = e[0] / NB;
    if (e[0] < 0) return;
    const int k = atomicAdd(next + r, 1);
    if (k < room) col[k] = (unsigned short)(e[1] / NB), val[k] = projected[e[0] - r * NB] * __int_as_float(e[5]) / NEAR_PI;
}
KERNEL far_pairs_count(unsigned n, Clusters c, const int *links, const int *list, const int *tally, int *count) {
    LANE(n);
    const int *l;
    const float coef = brought(l, lane, links, list, tally);
    if (coef == 0) return;
    int many = 0;
    each_share(c, l, coef, [&](int, float) { ++many; });
    if (many) atomicAdd(count + l[TO] + 1, many);
}
KERNEL far_pairs(unsigned n, Clusters c, const int *links, const int *list, const int *tally, int *next, int room, unsigned short *col, float *val) {
    LANE(n);
    const int *l;
    const float coef = brought(l, lane, links, list, tally);
    if (coef == 0) return;
    const int p = l[TO];
    each_share(c, l, coef, [&](int s, float share) {
        const int k = atomicAdd(next + p, 1);
        if (k < room) col[k] = (unsigned short)s, val[k] = share;
    });
}
// out [P]: the sums of the rows, and ``before`` [P] where that is given
KERNEL pairs_sums(unsigned n, const int *begin, int room, const float *val, const float *before, float *out) {
    LANE(n);
    double sum = before ? before[lane] : 0.;
    for (int k = begin[lane], end = least(begin[lane + 1], room); k < end; ++k) sum += val[k];
    out[lane] = float(sum);
}
// y [P, d] = F x for x [P, d], F in two parts (what stands, and what this update made; rows as above). A lane is a row of y and four of its columns (d: a multiple of four; x and y begin at a multiple of sixteen bytes):
// the lanes of a row read the same places of x side by side
FN void row_times(float4 &sum, int k, int end, const unsigned short *col, const float *val, const float *x, size_t d, int at) {
    for (; k + 1 < end; k += 2) {           // (two at a time: the second place of x is asked for before the first one is there)
        const float w0 = val[k], w1 = val[k + 1];
        const float4 a = *(const float4 *)(x + col[k] * d + at), b = *(const float4 *)(x + col[k + 1] * d + at);
        sum.x += w0 * a.x + w1 * b.x, sum.y += w0 * a.y + w1 * b.y, sum.z += w0 * a.z + w1 * b.z, sum.w += w0 * a.w + w1 * b.w;
    }
    if (k < end) {
        const float w = val[k];
        const float4 a = *(const float4 *)(x + col[k] * d + at);
        sum.x += w * a.x, sum.y += w * a.y, sum.z += w * a.z, sum.w += w * a.w;
    }
}
KERNEL pairs_times(unsigned n, int d, const int *begin0, const unsigned short *col0, const float *val0, const int *begin1, int room, const unsigned short *col1, const float *val1, const float *x, float *y) {
    LANE(n);
    const int per = d / 4, r = lane / per, at = 4 * (lane % per);
    float4 sum = {0, 0, 0, 0};
    row_times(sum, begin0[r], begin0[r + 1], col0, val0, x, d, at);
    row_times(sum, begin1[r], least(begin1[r + 1], room), col1, val1, x, d, at);
    *(float4 *)(y + size_t(lane) * 4) = sum;
}
// .. for any d: a lane is one number of y
KERNEL pairs_times_one(unsigned n, int d, const int *begin0, const unsigned short *col0, const float *val0, const int *begin1, int room, const unsigned short *col1, const float *val1, const float *x, float *y) {
    LANE(n);
    const int r = lane / d, at = lane % d;
    float sum = 0;
    for (int k = begin0[r]; k < begin0[r + 1]; ++k) sum += val0[k] * x[col0[k] * size_t(d) + at];
    for (int k = begin1[r], end = least(begin1[r + 1], room); k < end; ++k) sum += val1[k] * x[col1[k] * size_t(d) + at];
    y[lane] = sum;
}
