// What the operators of lobed patches send in one direction, from the numbers that a state holds for them. See lobes.py (Senders).
#pragma once
#include "../physical/kernel.cuh"

struct Senders {
    const int *lobes;                       // [operators, 9]: where its lists begin in ``first``, ``of``, ``share``, ``sends`` and ``waves``; its colours; its numbers: direction nodes, columns; nodes of a bin
    const int *first, *of;                  // the direction nodes that a cell of directions takes light from: of[first[cell]] ..
    const float *share, *sends;             // fours of floats: what such a node, and what a column, gives at the corners of a cell, colour after colour. sends: [cells, columns]
    const int *waves;                       // of every column its azimuth frequency and its partner: 1 at a cosine column (its sine column follows), 0 at one that has no sine
    const float *circle;                    // cosine and sine of the azimuth sectors
    int sectors, A;                         // azimuth sectors; outgoing direction nodes along an axis of a bin
};

// The light that an operator sends in one direction, for a unit of area: z, p where the direction lies in its bin. number(k, v): the k-th of the numbers of a
// place, red, green and blue. The lists are those of the sector at azimuth 0. In another one the nodes are taken from as many sectors further, and the
// columns, which are waves in azimuth, are turned.
template <class Number> FN void glance(const Senders &l, int op, int bin, const Between &z, const Between &p, Number number, float *L) {
    const int *m = l.lobes + 9 * op, ring = bin / l.sectors, sector = bin % l.sectors, colours = m[5], nodes = m[6], columns = m[7], inner = m[8];
    const int cell = (ring * (l.A - 1) + z.k) * (l.A - 1) + p.k;
    const float w[4] = {z.weight(0) * p.weight(0), z.weight(0) * p.weight(1), z.weight(1) * p.weight(0), z.weight(1) * p.weight(1)};
    const auto here = [&](const float4 &s) { return w[0] * s.x + w[1] * s.y + w[2] * s.z + w[3] * s.w; };
    float v[3], u[3];
    if (nodes) {
        const int *of = l.of + m[1];
        const float4 *share = (const float4 *)l.share + m[2];
        for (int k = l.first[m[0] + cell], last = l.first[m[0] + cell + 1]; k < last; ++k) {
            const int turned = (of[k] >> 16) + sector;
            number((of[k] & 0xffff) + (turned < l.sectors ? turned : turned - l.sectors) * inner, v);
            const float a = here(share[k * colours]);
            L[0] += a * v[0];
            L[1] += (colours == 1 ? a : here(share[k * colours + 1])) * v[1];
            L[2] += (colours == 1 ? a : here(share[k * colours + 2])) * v[2];
        }
    }
    const float4 *sends = (const float4 *)l.sends + m[3] + size_t(cell) * columns * colours;
    const int *waves = l.waves + 2 * m[4];
    for (int k = 0; k < columns; ++k) {
        const float *turn = l.circle + 2 * (waves[2 * k] * sector % l.sectors);
        number(nodes + k, v);
        if (!waves[2 * k + 1]) {                                        // (the same in every sector, or of the other sign in every second one)
            const float a = here(sends[k * colours]);
            L[0] += turn[0] * a * v[0];
            L[1] += turn[0] * (colours == 1 ? a : here(sends[k * colours + 1])) * v[1];
            L[2] += turn[0] * (colours == 1 ? a : here(sends[k * colours + 2])) * v[2];
            continue;
        }
        number(nodes + ++k, u);
        float a = 0, b = 0;
        for (int j = 0; j < 3; ++j) {
            if (j < colours) a = here(sends[(k - 1) * colours + j]), b = here(sends[k * colours + j]);
            L[j] += (a * turn[0] + b * turn[1]) * v[j] + (b * turn[0] - a * turn[1]) * u[j];
        }
    }
}
