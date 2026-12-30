// The common values of a read state at the nodes where patches of one smooth surface meet. See borders.py.
#include "../physical/kernel.cuh"

#ifndef NPHI
#define NPHI 16                             // azimuth sectors of the direction bins
#endif
constexpr int HALF = NPHI / 2;

// One launch for all lobes: a launch of a few microseconds costs the device as much again before the next one. Lobes [count, 6]: of each its first lane, its first node, its lanes a node, where its list in ``some`` begins and how
// long it is, where its numbers begin in ``sends``. A lane finds its lobe among the few that there are
enum { FIRST_LANE, FIRST_NODE, LANES, LIST, LISTED, NUMBERS, LOBE };
FN const int *lobe_of(const int *lobes, int count, unsigned lane) {
    int k = 0;
    while (k + 1 < count && unsigned(lobes[(k + 1) * LOBE + FIRST_LANE]) <= lane) ++k;
    return lobes + k * LOBE;
}
// The light at the nodes of flat patches: at [n]: their places in ``flat`` [.., 3]; per [n]: the radiance of a unit of flux there
KERNEL shine(unsigned n, const long long *at, const float *flat, const float *per, float *light) {
    LANE(n);
    for (int c = 0; c < 3; ++c) light[size_t(lane) * 3 + c] = flat[size_t(at[lane]) * 3 + c] * per[lane];
}
// What leaves nodes of lobed patches: of [nodes]: where in ``held`` [.., numbers, nodes, 3] the numbers of a node begin (in threes of floats); sends [numbers, 3]: what a unit of a number sends;
// some: the numbers that send any; per: null, or as in ``shine``. A lane adds up TILE of them, onto zeros in ``flux``
constexpr int TILE = 32;
KERNEL leave(unsigned n, const int *lobes, int count, const long long *of, const float *held, const float *sends, const int *some, const float *per, int nodes, float *flux) {
    LANE(n);
    const int *l = lobe_of(lobes, count, lane), at = lane - l[FIRST_LANE], node = l[FIRST_NODE] + at / l[LANES], first = at % l[LANES] * TILE;
    float sum[3] = {0, 0, 0};
    for (int k = first; k < least(first + TILE, l[LISTED]); ++k) {
        const int number = some[l[LIST] + k];
        const float *x = held + (of[node] + size_t(number) * nodes) * 3, *y = sends + size_t(l[NUMBERS] + number) * 3;
        for (int c = 0; c < 3; ++c) sum[c] += x[c] * y[c];
    }
    give(flux + size_t(node) * 3, per ? per[node] : 1, sum);
}

// light [n, 3]: every node takes the mean of its entries, first [n + 1], of and share [entries]; one without any stays
KERNEL mean(unsigned n, const int *first, const int *of, const float *share, const float *light, float *out) {
    LANE(n);
    float sum[3] = {0, 0, 0};
    if (first[lane] == first[lane + 1]) take(sum, 1, light + size_t(lane) * 3);
    for (int k = first[lane]; k < first[lane + 1]; ++k) take(sum, share[k], light + size_t(of[k]) * 3);
    for (int c = 0; c < 3; ++c) out[size_t(lane) * 3 + c] = sum[c];
}

struct Meet {
    const int *first;                       // [targets + 1]: the sources of a target among ..
    const long long *of;                    // .. all of them: where in ``held`` the numbers of the source's patch and node begin; below zero: -1 - its place in ``light``
    const float *share;                     // what it counts
    const float *turn;                      // the frame of the source's patch, turned about the normal against the target's: cosine and sine of its multiples by 0 .. HALF [.., HALF + 1, 2] (meet);
                                            // or how far it is turned, in steps of the nodes along the azimuth [..] (meet_nodes)
    const int *waves;                       // of every number of a lobe by columns its azimuth frequency and its partner (lobes.cuh, Senders)
    const float *even;                      // [numbers, 3]: the numbers of a patch that sends a unit of flux evenly
    const float *light;                     // [.., 3]
    int numbers, nodes;                     // numbers at a node; nodes of a patch
    int A;                                  // direction nodes along an axis of a bin (meet_nodes)
    const float *held;                      // [.., numbers, nodes, 3]
    float *out;                             // [targets, numbers, 3]
};

// The numbers of the light that columns send, waves in azimuth: a turn of the frame turns each pair of a frequency, cosine and sine, into each other
KERNEL meet(unsigned n, Meet m) {
    LANE(n);
    const int number = lane % m.numbers, target = lane / m.numbers, frequency = m.waves[2 * number], partner = m.waves[2 * number + 1];
    float sum[3] = {0, 0, 0};
    for (int k = m.first[target]; k < m.first[target + 1]; ++k) {
        const float w = m.share[k];
        if (m.of[k] < 0) {
            const float *x = m.light + size_t(-1 - m.of[k]) * 3, *y = m.even + number * 3;
            for (int c = 0; c < 3; ++c) sum[c] += w * x[c] * y[c];
            continue;
        }
        const float *x = m.held + (m.of[k] + size_t(number) * m.nodes) * 3, *turn = m.turn + (size_t(k) * (HALF + 1) + frequency) * 2;
        take(sum, w * turn[0], x);
        if (partner) take(sum, w * partner * turn[1], x + partner * m.nodes * 3);
    }
    for (int c = 0; c < 3; ++c) m.out[size_t(lane) * 3 + c] = sum[c];
}

// The same where the numbers are direction nodes. A ring has NPHI (A - 1) places along the azimuth; the place between two sectors is a node of either, with half of the light on each
KERNEL meet_nodes(unsigned n, Meet m) {
    LANE(n);
    const int number = lane % m.numbers, target = lane / m.numbers, inner = m.A * m.A, steps = m.A - 1, around = NPHI * steps;
    const int bin = number / inner, ring = bin / NPHI, i = number % inner / m.A, j = number % inner % m.A, place = bin % NPHI * steps + j;
    float sum[3] = {0, 0, 0};
    for (int k = m.first[target]; k < m.first[target + 1]; ++k) {
        if (m.of[k] < 0) {
            const float *x = m.light + size_t(-1 - m.of[k]) * 3, *y = m.even + number * 3;
            for (int c = 0; c < 3; ++c) sum[c] += m.share[k] * x[c] * y[c];
            continue;
        }
        const float w = m.share[k] * (j == 0 || j == steps ? .5f : 1.f), at = place - m.turn[k], below = floorf(at);
        for (int e = 0; e < 2; ++e) {
            const float part = w * (e ? at - below : 1 - (at - below));
            const int q = ((int(below) + e) % around + around) % around, sector = q / steps, p = q % steps;
            const auto node = [&](int s, int b) { return m.held + (m.of[k] + size_t((ring * NPHI + s) * inner + i * m.A + b) * m.nodes) * 3; };
            take(sum, part, node(sector, p));
            if (!p) take(sum, part, node((sector + NPHI - 1) % NPHI, steps));
        }
    }
    for (int c = 0; c < 3; ++c) m.out[size_t(lane) * 3 + c] = sum[c];
}

// Puts the light back into flat patches (see shine)
KERNEL put_flat(unsigned n, const long long *at, const float *light, const float *per, float *flat) {
    LANE(n);
    for (int c = 0; c < 3; ++c) flat[size_t(at[lane]) * 3 + c] = per[lane] > 0 ? light[size_t(lane) * 3 + c] / per[lane] : 0;
}
// Puts the numbers of the targets into the state, lobe after lobe (lobes, with LANES: the numbers of a target), each target's times what makes as much light of them as the common value says: at [targets]: where in ``held`` they
// begin; place [targets]: the target in ``light``; sent [targets, 3]: what its numbers send
KERNEL put(unsigned n, const int *lobes, int count, const long long *at, const int *place, const float *from, const float *sent, const float *light, const float *per, int nodes, float *held) {
    LANE(n);
    const int *l = lobe_of(lobes, count, lane), k = lane - l[FIRST_LANE], target = l[FIRST_NODE] + k / l[LANES];
    const float a = per[place[target]], *y = sent + size_t(target) * 3, *x = light + size_t(place[target]) * 3;
    float *to = held + (at[target] + size_t(k % l[LANES]) * nodes) * 3;
    for (int c = 0; c < 3; ++c) to[c] = from[size_t(lane) * 3 + c] * (a > 0 && y[c] > 0 ? x[c] / a / most(y[c], 1e-30f) : 0);
}
