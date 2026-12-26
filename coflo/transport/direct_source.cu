// The light that arrives at the points of the patches, onto a split incident state. See direct_source.py.
// ``arriving`` asks the light itself, on a scene that kernels can trace (coflo.physical.scene_kernel); it is launched with rays (coflo.physical.ray_kernel).
#include "../physical/scene_kernel.cuh"

struct Light {                              // at every point of the patches, ray after ray
    const float *red, *green, *blue;        // flux
    const int *bin;                         // the direction's bin
    const float *zz, *pp;                   // .. and its place in it
    int side, rays;                         // side x side points of a patch, u index first; rays of a point
    const int *patches;                     // the patches (null: all of them)
};

struct State {
    int NB, S, A;                           // direction bins; spatial and angular nodes along an axis
    const int *row;                         // of a patch: from 0 on the row of a flat one; -1 - k for the k-th of the others, first ``wholes`` full ones, then the lobed ones
    int wholes;
    const int *lands;                       // of a lobed one: its row in ``apart``, or -1
    float *flat, *full;                     // [flat patches, S^2, 3], [full patches, NB, S^2, A^2, 3] (null: there are none)
    float *apart;                           // [.., NB, A^2, S^2, 3]: light on its way to the numbers of the lobed patches (SplitField.landing)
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

// Every point: onto the bin moments of its patch, and where the direction counts onto the direction nodes. Rays that follow each other often go the
// same way: their parts are added up as long as they stay in one bin, and in one cell of its nodes.
KERNEL lay(unsigned n, Light l, State s) {
    LANE(n);
    const int cells = l.side * l.side, cell = lane % cells, p = patch_of(l, lane / cells), other = -1 - s.row[p], SS = s.S * s.S, AA = s.A * s.A;
    const int lands = other >= s.wholes && s.lands ? s.lands[other - s.wholes] : -1, along = lands < 0 ? AA : 1, across = lands < 0 ? 1 : SS;      // one node, one direction further
    const bool full = lands >= 0 || (other >= 0 && other < s.wholes);
    if (!full && !s.moments) return;
    const float u = (cell / l.side + .5f) / l.side, v = (cell % l.side + .5f) / l.side;
    const Between x(u * (s.S - 1), s.S), y(v * (s.S - 1), s.S);
    float *state = !full ? nullptr : (lands < 0 ? s.full + size_t(other) * s.NB * (SS * AA) * 3 : s.apart + size_t(lands) * s.NB * (SS * AA) * 3);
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
                give(state + (size_t(bin) * (SS * AA) + ((x.k + (k >> 1)) * s.S + y.k + (k & 1)) * along + (corner + (c >> 1) * s.A + (c & 1)) * across) * 3,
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

// ---------------------------------------------------------------------------------------------------- the light, asked on a scene of kernels
struct Points {                             // the points of the patches (DirectSource)
    const float *frame;                     // [patches, cells, 9]: point, normal and tangent, in the rest frame of the patch's surface
    const float *area;                      // [patches, side]: the area of a cell, by its place along u
    const float *along;                     // [cells, 2]: the numbers of a cell, for the point on an emitter
    const float *shift;                     // [patches, 2]: .. and the shift of them for a patch
    const int *surface;                     // [patches]: the surface of a patch
    const float *pose;                      // [surfaces, 3, 4]: from the rest frames to the world
    const int *patches;                     // the patches that are asked (null: all, in their order)
    int side, rays;                         // side x side cells a patch, rays a point
    int nz, nphi;                           // the direction bins of the carrier
    float turn, other;                      // the seed's shift of the two numbers
};

constexpr float GOLDEN[2] = {.7548776662466927f, .5698402909980532f};     // direct_source.GOLDEN

// The number that chose an emitter, as a number of [0, 1) once more, within that emitter's share: Mitsuba's scene.sample_emitter_direction draws the point on the
// emitter with it, so that two numbers a point are enough, and their strata stay whole in a scene of one emitter.
FN real once_more(const Scene &scene, real pick) {
    for (int k = 0; k < scene.lights && k < 4096; ++k) {
        const real chance = scene.glow[size_t(k) * tracer::G_COLUMNS + tracer::G_CHANCE];
        if (pick < chance || k == scene.lights - 1) return chance > 0 ? between(pick / chance, 0_r, real(.99999994)) : pick;
        pick -= chance;
    }
    return pick;
}

// DirectSource._arriving for the emitters of a scene: every ray of every point of the patches asks one direction towards the emitters (tracer::towards, with the
// numbers of the recorded kernel) and whether anything is in the way. Flux = area of the cell / rays x radiance / density x cosine; the direction's bin and its place
// in the bin (SurfaceCarrier.direction_coords). A ray that brings nothing has flux 0 and the bin 0.
KERNEL arriving(unsigned n, Scene scene, Points P, float *red, float *green, float *blue, int *bin, float *zz, float *pp) {
    LANE(n);
    using namespace tracer;
    const unsigned cells = P.side * P.side, point = lane / P.rays, ray = lane - point * P.rays, k = point / cells, cell = point - k * cells;
    const int patch = P.patches ? P.patches[k] : int(k);
    const float *f = P.frame + (size_t(patch) * cells + cell) * 9, *m = P.pose + size_t(P.surface[patch]) * 12;
    red[lane] = green[lane] = blue[lane] = zz[lane] = pp[lane] = 0, bin[lane] = 0;
    Surface x;                              // of the surface, what a shadow ray needs: the point and its side
    x.p = carried(m, read3(f)), x.ng = turned(m, read3(f + 3));
    const vec normal = x.ng, t = turned(m, read3(f + 6)), b = cross(normal, t);
    float number[2];
    for (int a = 0; a < 2; ++a) {
        float at = P.along[cell * 2 + a] * P.rays + P.shift[size_t(patch) * 2 + a] + (a ? P.other : P.turn);
        if (P.rays > 1) at += ray * GOLDEN[a];              // the numbers of one point follow each other
        number[a] = fminf(at - floorf(at), 1 - 0x1p-24f);
    }
    const Lit lit = towards(scene, x.p, number[0], once_more(scene, number[0]), number[1]);
    if (!(lit.pdf > 0)) return;
    const real c = dot(lit.d, normal);
    if (!(c > 0) || !reaches(scene, x, lit.d, lit.distance)) return;
    const real flux = c * (P.area[size_t(patch) * P.side + cell / P.side] / P.rays) / lit.pdf;
    const real z = least(c, 1_r), turns = (atan2(dot(lit.d, b), dot(lit.d, t)) + PI) / (2 * PI) * P.nphi;
    const real ring = between(floor(z * P.nz), 0_r, real(P.nz - 1)), sector = between(floor(turns), 0_r, real(P.nphi - 1)), low = ring / P.nz, high = (ring + 1) / P.nz;
    red[lane] = float(lit.L[0] * flux), green[lane] = float(lit.L[1] * flux), blue[lane] = float(lit.L[2] * flux);
    bin[lane] = int(ring) * P.nphi + int(sector);
    zz[lane] = float(between((z * z - low * low) / (high * high - low * low), 0_r, 1_r)), pp[lane] = float(between(turns - sector, 0_r, 1_r));
}
