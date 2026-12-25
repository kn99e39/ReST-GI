// The light that arrives at the points of the patches, onto a split incident state. See direct_source.py.
#include "../physical/kernel.cuh"

struct Light {                              // at every point of the patches, ray after ray
    const float *red, *green, *blue;        // flux
    const int *bin;                         // the direction's bin
    const float *zz, *pp;                   // .. and its place in it
    int side, rays;                         // side x side points of a patch, u index first; rays of a point
    const int *patches;                     // the patches (null: all of them)
};

struct State {
    int NB, S, A;                           // direction bins; spatial and angular nodes along an axis
    const int *row;                         // of a patch: from 0 on the row of a flat one, -1 - the row of a full one
    float *flat, *full;                     // [flat patches, S^2, 3], [full patches, NB, S^2, A^2, 3] (null: there are none)
    float *moments;                         // [NP, NB, 5, 3]: flux and its first moments of u, v, zz, pp (null: not kept)
};

FN int patch_of(const Light &l, int k) { return l.patches ? l.patches[k] : k; }

// the light that a patch receives, in ``side`` parts: RGB summed
KERNEL received(unsigned n, Light l, float *out) {
    LANE(n);
    const int many = l.side * l.rays;
    float sum = 0;
    for (size_t k = size_t(lane) * many; k < size_t(lane + 1) * many; ++k) sum += l.red[k] + l.green[k] + l.blue[k];
    out[lane] = sum;
}

// a node of a flat patch: the points under its hat (one ray each)
KERNEL flat(unsigned n, Light l, State s) {
    LANE(n);
    const int nodes = s.S * s.S, k = lane / nodes, a = lane % nodes / s.S, b = lane % s.S, row = s.row[patch_of(l, k)], step = l.side / (s.S - 1);
    if (row < 0) return;
    float sum[3] = {0, 0, 0};
    for (int i = most((a - 1) * step, 0); i < least((a + 1) * step, l.side); ++i) for (int j = most((b - 1) * step, 0); j < least((b + 1) * step, l.side); ++j) {
        const float w = (1 - fabsf((i + .5f) / step - a)) * (1 - fabsf((j + .5f) / step - b));
        const size_t at = (size_t(k) * l.side + i) * l.side + j;
        sum[0] += w * l.red[at]; sum[1] += w * l.green[at]; sum[2] += w * l.blue[at];
    }
    float *to = s.flat + (size_t(row) * nodes + lane % nodes) * 3;
    for (int c = 0; c < 3; ++c) to[c] += sum[c];
}

// Every point: onto the bin moments of its patch, and on a full patch onto the nodes of the state. Rays that follow each other often go the
// same way: their parts are added up as long as they stay in one bin, and in one cell of its nodes.
KERNEL lay(unsigned n, Light l, State s) {
    LANE(n);
    const int cells = l.side * l.side, cell = lane % cells, p = patch_of(l, lane / cells), row = s.row[p];
    const bool full = row < 0;
    if (!full && !s.moments) return;
    const float u = (cell / l.side + .5f) / l.side, v = (cell % l.side + .5f) / l.side;
    const Between x(u * (s.S - 1), s.S), y(v * (s.S - 1), s.S);
    float *state = full ? s.full + size_t(-1 - row) * s.NB * (s.S * s.S * s.A * s.A) * 3 : nullptr;
    int bin = -1, corner = -1;                                          // of the parts at hand
    float sum[3][3], near[4][3];                                        // flux, zz and pp times flux; at the four direction nodes
    for (int r = 0; r <= l.rays; ++r) {
        const size_t at = size_t(lane) * l.rays + r;
        const bool any = r < l.rays && l.red[at] + l.green[at] + l.blue[at] > 0;
        if (!any && r < l.rays) continue;
        const Between z(any ? l.zz[at] * (s.A - 1) : 0, s.A), t(any ? l.pp[at] * (s.A - 1) : 0, s.A);
        const int next = any ? l.bin[at] : -1, node = any ? z.k * s.A + t.k : -1;
        if (full && corner >= 0 && (next != bin || node != corner))
            for (int k = 0; k < 4; ++k) for (int c = 0; c < 4; ++c)
                give(state + ((size_t(bin) * s.S * s.S + (x.k + (k >> 1)) * s.S + y.k + (k & 1)) * (s.A * s.A) + corner + (c >> 1) * s.A + (c & 1)) * 3,
                     x.weight(k >> 1) * y.weight(k & 1), near[c]);
        if (s.moments && bin >= 0 && next != bin) {
            float *to = s.moments + (size_t(p) * s.NB + bin) * 15;
            give(to, 1, sum[0]); give(to + 3, u, sum[0]); give(to + 6, v, sum[0]); give(to + 9, 1, sum[1]); give(to + 12, 1, sum[2]);
        }
        if (!any) break;
        if (next != bin || node != corner) for (int c = 0; c < 4; ++c) for (int k = 0; k < 3; ++k) near[c][k] = 0;
        if (next != bin) for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k) sum[c][k] = 0;
        bin = next; corner = node;
        const float f[3] = {l.red[at], l.green[at], l.blue[at]};
        take(sum[0], 1, f); take(sum[1], l.zz[at], f); take(sum[2], l.pp[at], f);
        for (int c = 0; c < 4; ++c) take(near[c], z.weight(c >> 1) * t.weight(c & 1), f);
    }
}
