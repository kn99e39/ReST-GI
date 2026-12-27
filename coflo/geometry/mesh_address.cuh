// The address of a hit on a mesh surface in its atlas chart, as a function for kernels: AtlasChart.locate for hits that name their triangle. See
// mesh_address.py, whose kernel (mesh_address.cu) is this function for every lane. The arithmetic is the chart's own (double), and the steps are those of
// atlas.py, which stays the reference: the tables of its sections where they answer, else its sweep over the pieces of the patch. Between the two stands a sweep
// over the pieces that the line through the point meets, which the same tables list: the time of a launch is that of its slowest lane, and where 250,000 camera
// hits of the Dining Room were answered by the tables in 0.4 ms, 13 that swept patches of up to 2,000 pieces took the launch to 5 ms (WL150B).
//
//     atlas::Address a;                                                   // in a kernel that has the hit of a ray: MeshAddress.given_to(program) is its MeshCharts
//     if (atlas::address(charts, surface, prim, atlas::D3{p.x, p.y, p.z}, atlas::D3{w.x, w.y, w.z}, a)) .. a.patch, a.bin, a.q, a.cosine
//
// ``atlas::rectangle`` is the same for the carrier's rectangles, whose patches are the cells of a grid, and ``atlas::located`` asks the one and then the other: a
// kernel that traces rays through a room of meshes and rectangles then has the address of every hit.
// Everything but ``MeshCharts`` lives in the namespace ``atlas``.
#pragma once
#include "../physical/kernel.cuh"

struct MeshCharts {
    const long long *base;              // [surfaces, BASES]: whether a surface has a chart with tables, where its tables begin, their sizes, its numbers
    const double *pose;                 // [surfaces, 2, 3, 4]: from the rest frame to the world, and back
    const long long *s_off, *s_cnt, *tri_chart, *c_n, *f_key, *f_patch, *p_off, *p_cnt, *x_off, *x_cnt, *y_key, *y_off, *y_cnt, *y_piece, *t_tri, *x_key, *x_pos;
    const double *tri_x, *tri_ab, *c_lo, *c_cell, *p_amin, *p_amax, *t_ab, *t_rho, *t_normal, *t_tangent, *t_geo, *t_da, *x_a, *x_T0, *x_T1, *x_B0, *x_B1;
    const bool *p_swap, *x_ok;
    const double *flat;                 // [surfaces, FLATS]: the carrier's rectangles
    int nz, nphi;
    int sweep;                          // the most pieces of a patch that a lane goes through one by one (BY_PATCH); a hit on a patch of more is left to the carrier
};

namespace atlas {

enum { HAS, TRI, SPLIT, CHART, F, F_N, PATCH, Y, Y_N, YP, PIECE, XA, XA_N, X, X_N, XB, K, P, PIECES, G, SMOOTH, TWO, TRIANGLES, FIRST, BASES };   // mesh_address.BASES

struct D3 { double x, y, z; };
FN D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FN D3 operator-(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN D3 operator*(double s, D3 a) { return {s * a.x, s * a.y, s * a.z}; }
FN double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN D3 cross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
FN double norm(D3 a) { return sqrt(dot(a, a)); }
FN D3 at3(const double *x) { return {x[0], x[1], x[2]}; }
FN D3 turned(const double *m, D3 v) { return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[4] * v.x + m[5] * v.y + m[6] * v.z, m[8] * v.x + m[9] * v.y + m[10] * v.z}; }
FN D3 turned_back(const double *m, D3 v) { return {m[0] * v.x + m[4] * v.y + m[8] * v.z, m[1] * v.x + m[5] * v.y + m[9] * v.z, m[2] * v.x + m[6] * v.y + m[10] * v.z}; }
FN D3 carried(const double *m, D3 p) { return turned(m, p) + D3{m[3], m[7], m[11]}; }

// the first place of n sorted keys whose key is not below ``key``, at most n - 1 (torch.searchsorted, clamped)
FN long long lower(const long long *keys, long long n, long long key) {
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = (lo + hi) >> 1;
        if (keys[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo < n - 1 ? lo : n - 1;
}

// where a point lies in a triangle with the corners x [3, 3]: the weights of the second and third corner, and whether the triangle has an area
struct Inside { double w1, w2, den; };
FN Inside inside(const double *x, D3 p) {
    const D3 o = at3(x), e1 = at3(x + 3) - o, e2 = at3(x + 6) - o, d = p - o;
    const double d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2), b1 = dot(d, e1), b2 = dot(d, e2), den = d11 * d22 - d12 * d12, over = most(den, 1e-300);
    return {(d22 * b1 - d12 * b2) / over, (d11 * b2 - d12 * b1) / over, den};
}

// mesh._section: the section of a piece (a0, b0, a1, b1, a2, b2, sorted by a) with the line of constant a
struct Section { double lo, hi, length; };
FN Section section(const double *ab, double a, bool top) {
    const double a0 = ab[0], b0 = ab[1], a1 = ab[2], b1 = ab[3], a2 = ab[4], b2 = ab[5];
    const auto along = [](double x, double w) { return x / (w > 0 ? w : 1.); };
    const double longer = b0 + (b2 - b0) * along(a - a0, a2 - a0);
    const double shorter = a < a1 ? b0 + (b1 - b0) * along(a - a0, a1 - a0) : b1 + (b2 - b1) * along(a - a1, a2 - a1);
    const double lo = least(longer, shorter), hi = most(longer, shorter);
    const bool in = top ? (a > a0 && a <= a2) : (a >= a0 && a < a2);
    return {lo, hi, in ? hi - lo : 0.};
}

struct Address {
    long long patch, bin;               // the carrier's patch and direction bin
    double q[4];                        // (u, v) on the patch, and where the direction lies in its bin (zz, pp)
    double cosine;                      // of the direction against the normal of the addressed side
    int way;                            // which way the section at the point was found (on a mesh)
};

// The ways to the section at a point, in the order in which they are tried: the sums that the chart's tables hold for the interval of the point's line; the pieces that
// the line meets, one by one, as the tables list them; all pieces of the patch.
enum { BY_TABLES, BY_INTERVAL, BY_PATCH };

// surface: the carrier's surface; prim: the triangle of its mesh; point: of the world; w: the unit direction away from the surface -> SurfaceCarrier.address.
// false: the hit is left to the carrier (a surface without a chart with tables, a triangle that lies in no chart, a patch of more than C.sweep pieces where only the last way is
// left: a lane holds the device for some 4 ms every thousand pieces). way: the first way to try (for comparisons).
FN bool address(const MeshCharts &C, int surface, int prim, D3 point, D3 w, Address &out, int way = BY_TABLES) {
    const long long *B = C.base + size_t(surface) * BASES;
    if (!B[HAS]) return false;
    const double *m = C.pose + size_t(surface) * 24;
    const D3 x = carried(m + 12, point);
    // the split triangle that holds the point (AtlasChart._part)
    const long long triangle = between((long long)prim, 0LL, B[TRIANGLES] - 1), first = C.s_off[B[TRI] + triangle], parts = C.s_cnt[B[TRI] + triangle];
    if (parts < 1) return false;
    long long pr = first;
    if (parts > 1) {
        double best = -1e300;
        for (long long k = 0; k < parts && k < (1 << 20); ++k) {
            const Inside i = inside(C.tri_x + (B[SPLIT] + first + k) * 9, x);
            const double in = i.den > 0 && C.tri_chart[B[SPLIT] + first + k] >= 0 ? least(least(i.w1, i.w2), 1 - i.w1 - i.w2) : -1e300;
            if (in > best) best = in, pr = first + k;
        }
    }
    // its patch and the point's parameters there (_triangle_patch)
    const long long chart = C.tri_chart[B[SPLIT] + pr];
    if (chart < 0) return false;
    const Inside i = inside(C.tri_x + (B[SPLIT] + pr) * 9, x);
    const double *tp = C.tri_ab + (B[SPLIT] + pr) * 6, *c_lo = C.c_lo + (B[CHART] + chart) * 2, *c_cell = C.c_cell + (B[CHART] + chart) * 2;
    const long long *c_n = C.c_n + (B[CHART] + chart) * 2;
    const double ab[2] = {tp[0] + i.w1 * (tp[2] - tp[0]) + i.w2 * (tp[4] - tp[0]), tp[1] + i.w1 * (tp[3] - tp[1]) + i.w2 * (tp[5] - tp[1])};
    const long long cell0 = least(most((long long)floor((ab[0] - c_lo[0]) / c_cell[0]), 0LL), c_n[0] - 1), cell1 = least(most((long long)floor((ab[1] - c_lo[1]) / c_cell[1]), 0LL), c_n[1] - 1);
    const long long *f_key = C.f_key + B[F], key = pr * B[K] + cell0 * c_n[1] + cell1;
    long long pos = lower(f_key, B[F_N], key);
    if (f_key[pos] != key) {                                            // any part of the triangle
        pos = lower(f_key, B[F_N], pr * B[K]);
        if (f_key[pos] / B[K] != pr) return false;
    }
    const long long g = C.f_patch[B[F] + pos];
    const bool swap = C.p_swap[B[PATCH] + g];
    const double a = swap ? ab[1] : ab[0], b = swap ? ab[0] : ab[1];
    const bool top = a >= C.p_amax[B[PATCH] + g];
    const auto off_piece = [&](long long c, const Section &s) {         // how far the point lies off a piece, in the chart
        const double *t = C.t_ab + (B[PIECE] + c) * 6;
        const double d = most(most(most(t[0] - a, a - t[4]), most(s.lo - b, b - s.hi)), 0.);
        return s.length <= 0 && s.lo < s.hi ? d + 1e-30 : d;
    };
    long long j = 0;
    double v = 0;
    // the piece of the point among the pieces of its split triangle in the patch, and the section there, from the tables (_coords_table)
    const auto from_tables = [&]() {
        if (!B[X_N]) return false;
        const long long *y_key = C.y_key + B[Y], ykey = pr * B[P] + g, yp = lower(y_key, B[Y_N], ykey);
        if (y_key[yp] != ykey) return false;
        const long long off = C.y_off[B[Y] + yp], count = C.y_cnt[B[Y] + yp];
        if (count > 16 || count < 1) return false;
        double best = 0, lo_j = 0, hi_j = 0;
        for (long long k = 0; k < count; ++k) {
            const long long c = C.y_piece[B[YP] + off + k];
            const Section s = section(C.t_ab + (B[PIECE] + c) * 6, a, top);
            const double d = off_piece(c, s);
            if (k == 0 || d < best) best = d, j = c, lo_j = s.lo, hi_j = s.hi;
        }
        if (best != 0) return false;
        long long lo = C.x_off[B[PATCH] + g], hi = lo + C.x_cnt[B[PATCH] + g] - 2;           // the interval of a in the patch (_interval)
        if (hi < lo) return false;
        const double *x_a = C.x_a + B[XA];
        for (int step = 0; lo < hi && step < 64; ++step) {              // the last value that is not above a
            const long long mid = (lo + hi + 1) >> 1;
            if (x_a[mid] <= a) lo = mid; else hi = mid - 1;
        }
        const double a0 = x_a[lo], width = x_a[least(lo + 1, B[XA_N] - 1)] - a0, t = (a - a0) / (width > 0 ? width : 1.);
        if (!(width > 0 && t >= -1e-9 && t <= 1 + 1e-9 && C.x_ok[B[XA] + lo])) return false;
        const long long *x_key = C.x_key + B[X], xkey = lo * B[PIECES] + j, at = lower(x_key, B[X_N], xkey);
        if (x_key[at] != xkey) return false;
        const long long entry = B[XB] + C.x_pos[B[X] + at];
        const double total = C.x_T0[B[XA] + lo] + t * (C.x_T1[B[XA] + lo] - C.x_T0[B[XA] + lo]);
        if (!(total > 0)) return false;
        const double before = C.x_B0[entry] + t * (C.x_B1[entry] - C.x_B0[entry]), inner = C.t_rho[B[PIECE] + j] * least(most(b - lo_j, 0.), hi_j - lo_j);
        v = between((before + inner) / total, 0., 1.);
        return true;
    };
    // .. or from the pieces that the line of constant a meets. They are the entries of its interval in the same tables, in the order of the pieces: this is the sweep below
    // without the pieces that add nothing to it. For intervals in which pieces overlap in the chart, points off every piece and triangles with more than 16 pieces in
    // the patch. A list that is longer than the patch has pieces is not one of these tables: the sweep below, which no table bounds but the patch's own number, answers then
    const auto from_interval = [&]() {
        if (!B[X_N]) return false;
        const long long pieces = C.p_cnt[B[PATCH] + g], *y_key = C.y_key + B[Y], ykey = pr * B[P] + g, yp = lower(y_key, B[Y_N], ykey);
        if (y_key[yp] != ykey) return false;
        const long long off = C.y_off[B[Y] + yp], count = C.y_cnt[B[Y] + yp];
        if (count < 1 || count > pieces) return false;
        double best = 0, lo_j = 0, hi_j = 0;
        for (long long k = 0; k < count; ++k) {                         // the nearest piece of the split triangle
            const long long c = C.y_piece[B[YP] + off + k];
            const Section s = section(C.t_ab + (B[PIECE] + c) * 6, a, top);
            const double d = off_piece(c, s);
            if (k == 0 || d < best) best = d, j = c, lo_j = s.lo, hi_j = s.hi;
        }
        long long lo = C.x_off[B[PATCH] + g], hi = lo + C.x_cnt[B[PATCH] + g] - 2;
        if (hi < lo) return false;
        const double *x_a = C.x_a + B[XA];
        for (int step = 0; lo < hi && step < 64; ++step) {
            const long long mid = (lo + hi + 1) >> 1;
            if (x_a[mid] <= a) lo = mid; else hi = mid - 1;
        }
        const double a0 = x_a[lo], a1 = x_a[least(lo + 1, B[XA_N] - 1)];
        if (!(a0 < a1 && a0 <= a && a <= a1)) return false;             // a line outside the patch
        const long long *x_key = C.x_key + B[X], from = lower(x_key, B[X_N], lo * B[PIECES]);
        const double mid_j = .5 * (lo_j + hi_j);
        double total = 0, before = 0;
        for (long long k = 0; from + k < B[X_N] && x_key[from + k] / B[PIECES] == lo; ++k) {
            if (k == pieces) return false;
            const long long c = x_key[from + k] - lo * B[PIECES];
            const Section s = section(C.t_ab + (B[PIECE] + c) * 6, a, top);
            const double mid = .5 * (s.lo + s.hi), length = C.t_rho[B[PIECE] + c] * s.length;
            total += length;
            if (mid < mid_j || (mid == mid_j && c < j)) before += length;
        }
        const double inner = C.t_rho[B[PIECE] + j] * least(most(b - lo_j, 0.), hi_j - lo_j);
        v = total > 0 ? between((before + inner) / most(total, 1e-300), 0., 1.) : .5;
        return true;
    };
    out.way = way <= BY_TABLES && from_tables() ? BY_TABLES : way <= BY_INTERVAL && from_interval() ? BY_INTERVAL : BY_PATCH;
    // .. or from all pieces of the patch (_coords_sweep): the nearest piece of the split triangle, and what the line of constant a meets before it
    if (out.way == BY_PATCH) {
        if (C.p_cnt[B[PATCH] + g] > C.sweep) return false;
        const long long begin = C.p_off[B[PATCH] + g], end = begin + C.p_cnt[B[PATCH] + g];
        double best = 1e300, total = 0, lo_j = 0, hi_j = 0;
        j = begin;
        for (long long c = begin; c < end; ++c) {
            const Section s = section(C.t_ab + (B[PIECE] + c) * 6, a, top);
            total += C.t_rho[B[PIECE] + c] * s.length;
            const double d = C.t_tri[B[PIECE] + c] == pr ? off_piece(c, s) : 1e300;
            if (c == begin || d < best) best = d, j = c, lo_j = s.lo, hi_j = s.hi;
        }
        const double mid_j = .5 * (lo_j + hi_j);
        double before = 0;
        for (long long c = begin; c < end; ++c) {
            const Section s = section(C.t_ab + (B[PIECE] + c) * 6, a, top);
            const double mid = .5 * (s.lo + s.hi);
            if (mid < mid_j || (mid == mid_j && c < j)) before += C.t_rho[B[PIECE] + c] * s.length;
        }
        const double inner = C.t_rho[B[PIECE] + j] * least(most(b - lo_j, 0.), hi_j - lo_j);
        v = total > 0 ? between((before + inner) / most(total, 1e-300), 0., 1.) : .5;
    }
    const double a_lo = C.p_amin[B[PATCH] + g], a_hi = C.p_amax[B[PATCH] + g], u = between((a - a_lo) / most(a_hi - a_lo, 1e-300), 0., 1.);
    // the frame of the addressed side (_weights, _normal_at, _frame_at), in the world
    const double *t_ab = C.t_ab + (B[PIECE] + j) * 6;
    double det = (t_ab[2] - t_ab[0]) * (t_ab[5] - t_ab[1]) - (t_ab[4] - t_ab[0]) * (t_ab[3] - t_ab[1]);
    det = fabs(det) > 0 ? det : 1.;
    const double w1 = ((a - t_ab[0]) * (t_ab[5] - t_ab[1]) - (t_ab[4] - t_ab[0]) * (b - t_ab[1])) / det, w2 = ((t_ab[2] - t_ab[0]) * (b - t_ab[1]) - (a - t_ab[0]) * (t_ab[3] - t_ab[1])) / det, w0 = 1 - w1 - w2;
    const auto mixed = [&](const double *rows) { return w0 * at3(rows) + w1 * at3(rows + 3) + w2 * at3(rows + 6); };
    D3 normal = at3(C.t_geo + (B[PIECE] + j) * 3);
    if (B[SMOOTH]) {
        const D3 own = mixed(C.t_normal + (B[PIECE] + j) * 9);
        const double length = norm(own);
        if (isfinite(length) && !(length < 1e-12)) normal = (1 / most(length, 1e-30)) * own;
    }
    const bool back = B[TWO] && dot(normal, turned_back(m, w)) < 0;
    D3 tangent = mixed(C.t_tangent + (B[PIECE] + j) * 9);
    tangent = tangent - dot(tangent, normal) * normal;
    if (norm(tangent) < 1e-6) {
        const D3 along = at3(C.t_da + (B[PIECE] + j) * 3);
        tangent = along - dot(along, normal) * normal;
    }
    tangent = (1 / most(norm(tangent), 1e-300)) * tangent;
    const D3 nw = turned(m, back ? -1. * normal : normal);
    D3 tw = turned(m, tangent);
    tw = tw - dot(tw, nw) * nw;
    tw = (1 / most(norm(tw), 1e-30)) * tw;
    const D3 bw = cross(nw, tw);
    // SurfaceCarrier.direction_coords
    const double pi = 3.14159265358979323846, z = between(dot(w, nw), 0., 1.), turn = (atan2(dot(w, bw), dot(w, tw)) + pi) / (2 * pi);
    const long long ring = between((long long)floor(z * C.nz), 0LL, (long long)C.nz - 1), sector = between((long long)floor(turn * C.nphi), 0LL, (long long)C.nphi - 1);
    const double z0 = double(ring) / C.nz, z1 = double(ring + 1) / C.nz;
    out.q[0] = u, out.q[1] = v, out.q[2] = between((z * z - z0 * z0) / (z1 * z1 - z0 * z0), 0., 1.), out.q[3] = between(turn * C.nphi - sector, 0., 1.);
    out.patch = B[FIRST] + g + (back ? B[G] : 0);
    out.bin = ring * C.nphi + sector;
    out.cosine = z;
    return true;
}

enum { R_IS, R_TWO, R_NU, R_NV, R_FRONT, R_BACK, R_O, R_EU = R_O + 3, R_EV = R_EU + 3, FLATS = R_EV + 3 };      // mesh_address.FLATS: whether the surface is a rectangle, has two sides, its
                                                                                                                // patches along its edges, the first patch of its front and of its back, a corner and the edges from it

// The address of a point on a rectangle of the carrier: SurfaceCarrier.locate and direction_coords for a surface of the kind "rect", in their arithmetic. point: of the
// world; w: the unit direction away from the surface. false: the surface is no rectangle.
FN bool rectangle(const MeshCharts &C, int surface, D3 point, D3 w, Address &out) {
    const double *R = C.flat + size_t(surface) * FLATS;
    if (!(R[R_IS] > 0)) return false;
    const double *m = C.pose + size_t(surface) * 24;                    // of a rectangle: from its own frame to the world, and back
    const D3 q = carried(m + 12, point), o = at3(R + R_O), eu = at3(R + R_EU), ev = at3(R + R_EV), up = cross(eu, ev);
    D3 nw = turned_back(m + 12, (1 / most(norm(up), 1e-30)) * up);      // (a normal goes to the world by the inverse, transposed)
    nw = (1 / most(norm(nw), 1e-30)) * nw;
    const bool back = R[R_TWO] > 0 && dot(w, nw) < 0;
    const double u = between(dot(q - o, eu) / dot(eu, eu), 0., 1 - 1e-12), v = between(dot(q - o, ev) / dot(ev, ev), 0., 1 - 1e-12);
    const long long nu = (long long)R[R_NU], nv = (long long)R[R_NV], iu = (long long)floor(u * nu), iv = (long long)floor(v * nv);
    if (back) nw = -1. * nw;
    D3 tw = turned(m, (1 / most(norm(eu), 1e-30)) * eu);
    tw = tw - dot(tw, nw) * nw;
    tw = (1 / most(norm(tw), 1e-30)) * tw;
    const D3 bw = cross(nw, tw);
    const double pi = 3.14159265358979323846, z = between(dot(w, nw), 0., 1.), turn = (atan2(dot(w, bw), dot(w, tw)) + pi) / (2 * pi);
    const long long ring = between((long long)floor(z * C.nz), 0LL, (long long)C.nz - 1), sector = between((long long)floor(turn * C.nphi), 0LL, (long long)C.nphi - 1);
    const double z0 = double(ring) / C.nz, z1 = double(ring + 1) / C.nz;
    out.q[0] = u * nu - iu, out.q[1] = v * nv - iv, out.q[2] = between((z * z - z0 * z0) / (z1 * z1 - z0 * z0), 0., 1.), out.q[3] = between(turn * C.nphi - sector, 0., 1.);
    out.patch = (long long)R[back ? R_BACK : R_FRONT] + iu + nu * iv;
    out.bin = ring * C.nphi + sector;
    out.cosine = z;
    out.way = BY_TABLES;
    return true;
}

// the address of a hit on any surface of the carrier that this file knows: a mesh with a chart of tables (prim: its triangle), or a rectangle
FN bool located(const MeshCharts &C, int surface, int prim, D3 point, D3 w, Address &out) { return address(C, surface, prim, point, w, out) || rectangle(C, surface, point, w, out); }

}   // namespace atlas
