// The address of what a ray meets, in single precision, from the weights that the ray tracing units give for the hit in its triangle. See hit_address.py.
//
//     atlas::Spot a;                                                      // HitAddress.given_to(program) is its HitCharts
//     if (atlas::met(charts, scene.pose + 12 * size_t(shape), hit.prim, hit.u, hit.v, w, a)) .. a.patch, a.bin, a.q
//
// false: these tables do not answer (hit_address.py says when). atlas::located (mesh_address.cuh) is the general way, in the charts' own double precision.
#pragma once
#include "mesh_address.cuh"

struct HitCharts {                      // rows of four numbers, floats and integers (as their bits) side by side
    const int *split;                   // [triangles of the scene, 2]: the first part of a triangle, and how many it has (0: these tables do not know it)
    const float *inside;                // [parts, 2, 3]: the weights of a part's second and third corner at a place of its triangle, by 1 and the weights of the triangle's second and third corner
    const int *part;                    // [parts, 2, 4]: the place in the chart along its two axes, in cells of the chart from the first one that the part touches, by the same three numbers; and where its cells begin in
                                        // ``cell``; how many it touches along both axes (16 bits each; 0: it has no chart)
    const int *cell;                    // of a part's box of cells, the first axis outside: its spot, or -1
    const int *spot;                    // [spots, 3, 4]: what a part has in one cell of its chart, which is of one patch: (place of the cell's corner on the patch [2], the size of a cell [2]), along the patch's sweep and across it;
                                        // (the patch, the first of the part's pieces there, how many (0: the patch is the cell) and from bit 16 on whether the patch sweeps along the chart's second axis,
                                        // 1 / its length); (its first span, how many, the patches from this side of the surface to the other one (0: it has one side), -)
    const int *piece;                   // [pieces, 3, 4]: the corners on the patch (a0, b0, a1, b1), (a2, b2, the density, -), sorted by a; (the first span of the patch that it crosses, its first entry, how many, -)
    const float *corner;                // [pieces, 20]: the normals of the three corners, then their tangents, as the shape was loaded
    const int *span;                    // [spans, 4]: between two neighbouring vertices of a patch: where it begins, 1 / its length (0: the tables do not answer there), the weighted length of a line at its two ends
    const int *near;                    // [spans]: of a patch with n spans the last one that begins no later than k / n of its length
    const float *before;                // [entries, 2]: piece after piece, span after span: the weighted length before the piece at the two ends of the span
    int nz, nphi;
};

namespace atlas {

struct Spot { int patch, bin; float q[4]; };                            // q: the place on the patch, and where the direction lies in its bin

FN float4 four(const int *rows, size_t k) { return ((const float4 *)rows)[k]; }

// prim: the triangle as the scene counts it; w1, w2: the weights of its second and third corner; w: the unit direction away from the surface; pose [3, 4]: the motion of the shape from where it was loaded
FN bool met(const HitCharts &H, const float *pose, int prim, float w1, float w2, vec w, Spot &out) {
    const int *own = H.split + 2 * size_t(prim);
    int part = own[0];
    if (own[1] > 1) {                                                   // the part of the triangle that holds the place
        float best = -1e30f;
        for (int k = own[0]; k < own[0] + own[1]; ++k) {
            const float *m = H.inside + 6 * size_t(k), a = m[0] + w1 * m[1] + w2 * m[2], b = m[3] + w1 * m[4] + w2 * m[5], in = least(least(a, b), 1 - a - b);
            if (in > best) best = in, part = k;
        }
    } else if (!own[1]) return false;
    const float4 x = four(H.part, 2 * size_t(part)), y = four(H.part, 2 * size_t(part) + 1);
    const int along = __float_as_int(y.w) & 0xffff, across = __float_as_int(y.w) >> 16;
    if (!along) return false;
    const float ca = x.x + w1 * x.y + w2 * x.z, cb = y.x + w1 * y.y + w2 * y.z;
    const int ia = between(int(floorf(ca)), 0, along - 1), ib = between(int(floorf(cb)), 0, across - 1), at = H.cell[size_t(__float_as_int(x.w)) + size_t(ia) * across + ib];
    if (at < 0) return false;
    const float4 s = four(H.spot, 3 * size_t(at)), t = four(H.spot, 3 * size_t(at) + 1), r = four(H.spot, 3 * size_t(at) + 2);
    const int kind = __float_as_int(t.z), many = kind & 0xffff, first = __float_as_int(t.y);
    const float a = (kind >> 16 ? cb - ib : ca - ia) * s.z + s.x, b = (kind >> 16 ? ca - ia : cb - ib) * s.w + s.y, u = between(a * t.w, 0.f, 1.f);
    float v = between(b, 0.f, 1.f), second = 0, third = 0;
    int piece = first;
    if (many) {
        // the piece that holds the point, or else the nearest one, and where the line of constant a crosses it
        float best = 1e30f, low = 0, high = 0;
        float4 p = {0, 0, 0, 0}, q = {0, 0, 0, 0};
        const auto share = [](float x, float of) { return between(x / most(of, 1e-30f), 0.f, 1.f); };
        for (int k = first; k < first + many; ++k) {
            const float4 c = four(H.piece, 3 * size_t(k)), d = four(H.piece, 3 * size_t(k) + 1);
            const float longer = c.y + (d.y - c.y) * share(a - c.x, d.x - c.x), shorter = a < c.z ? c.y + (c.w - c.y) * share(a - c.x, c.z - c.x) : c.w + (d.y - c.w) * share(a - c.z, d.x - c.z);
            const float lo = least(longer, shorter), hi = most(longer, shorter), off = most(most(c.x - a, a - d.x), most(lo - b, b - hi));
            if (off < best) best = off, piece = k, low = lo, high = hi, p = c, q = d;
        }
        if (!(best <= 1e-3f * (s.z + s.w))) return false;
        // the span of a, and there what lies before the piece
        const int from = __float_as_int(r.x), spans = __float_as_int(r.y), guess = between(int(u * spans), 0, spans - 1);
        int lo = H.near[from + guess], hi = guess + 1 < spans ? H.near[from + guess + 1] : spans - 1;
        for (int step = 0; lo < hi && step < 32; ++step) {
            const int mid = (lo + hi + 1) >> 1;
            if (four(H.span, size_t(from) + mid).x <= a) lo = mid; else hi = mid - 1;
        }
        const float4 e = four(H.piece, 3 * size_t(piece) + 2);
        const int begins = __float_as_int(e.x), entries = __float_as_int(e.z);
        if (entries < 1) return false;
        lo = between(lo, begins, begins + entries - 1);                 // (on the edge of the piece the span beside it can come out)
        const float4 i = four(H.span, size_t(from) + lo);
        const float f = between((a - i.x) * i.y, 0.f, 1.f), total = i.z + f * (i.w - i.z), *before = H.before + 2 * (size_t(__float_as_int(e.y)) + lo - begins);
        if (!(i.y > 0 && total > 0)) return false;
        v = between((before[0] + f * (before[1] - before[0]) + q.z * between(b - low, 0.f, high - low)) / total, 0.f, 1.f);
        const float det = (p.z - p.x) * (q.y - p.y) - (q.x - p.x) * (p.w - p.y), over = fabsf(det) > 0 ? 1 / det : 0;
        second = between(((a - p.x) * (q.y - p.y) - (q.x - p.x) * (b - p.y)) * over, 0.f, 1.f), third = between(((p.z - p.x) * (b - p.y) - (a - p.x) * (p.w - p.y)) * over, 0.f, 1 - second);
    }
    // the frame of the addressed side, in the world
    const float *c = H.corner + 20 * size_t(piece), w0 = 1 - second - third;
    const auto mixed = [&](const float *n) { return vec{w0 * n[0] + second * n[3] + third * n[6], w0 * n[1] + second * n[4] + third * n[7], w0 * n[2] + second * n[5] + third * n[8]}; };
    const auto placed = [&](vec v) { return vec{pose[0] * v.x + pose[1] * v.y + pose[2] * v.z, pose[4] * v.x + pose[5] * v.y + pose[6] * v.z, pose[8] * v.x + pose[9] * v.y + pose[10] * v.z}; };
    vec n = placed(mixed(c)), g = placed(mixed(c + 9));
    const float length = norm(n);
    if (!(length > 1e-6f)) return false;
    n = (1 / length) * n;
    g = g - dot(g, n) * n;
    const float wide = norm(g);
    if (!(wide > 1e-5f)) return false;
    g = (1 / wide) * g;
    const int other = __float_as_int(r.z);
    const bool back = other && dot(n, w) < 0;
    if (back) n = -1 * n;
    // SurfaceCarrier.direction_coords
    const float z = between(dot(w, n), 0.f, 1.f), turn = (atan2f(dot(w, cross(n, g)), dot(w, g)) + PI) / (2 * PI) * H.nphi;
    const int ring = between(int(z * H.nz), 0, H.nz - 1), sector = between(int(turn), 0, H.nphi - 1);
    out.q[0] = u, out.q[1] = v, out.q[2] = between((z * H.nz * z * H.nz - float(ring) * ring) / (2 * ring + 1), 0.f, 1.f), out.q[3] = between(turn - sector, 0.f, 1.f);
    out.patch = __float_as_int(t.x) + (back ? other : 0), out.bin = ring * H.nphi + sector;
    return true;
}

}   // namespace atlas
