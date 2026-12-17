// WL128 convex boundary interface and WL130 camera state transition.
// One invocation owns all connected orders of a lane. No shape-specific recurrence.
#define INF (__longlong_as_double(0x7ff0000000000000LL))

struct V3 { double x, y, z; };
__device__ V3 read3(const double* a) { return {a[0], a[1], a[2]}; }
__device__ void store3(double* a, V3 x) { a[0] = x.x; a[1] = x.y; a[2] = x.z; }
__device__ V3 add(V3 a, V3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ V3 sub(V3 a, V3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ V3 scale(V3 a, double b) { return {a.x*b, a.y*b, a.z*b}; }
__device__ V3 mul(V3 a, V3 b) { return {a.x*b.x, a.y*b.y, a.z*b.z}; }
// The retained Torch size-three reduction accumulates components 0 and 2 before 1.
__device__ double dot(V3 a, V3 b) { return (a.x*b.x + a.z*b.z) + a.y*b.y; }
__device__ V3 unit(V3 a) {
    const double d = sqrt(dot(a, a));
    return {a.x/d, a.y/d, a.z/d};
}

struct Domain {
    const double* row; // xyz, plane offset or ball radius, constraint kind
    const double* absorption;
    int count;
    int fused_plane_dot;
    double ior, entry_eps, leave_eps, stop;
};

struct Interval { double lo, hi; };
__device__ double plane_dot(V3 x, V3 n, int fused) {
    if (!fused) return (x.x*n.x + x.y*n.y) + x.z*n.z;
    // The historical dense rim backend evaluates these three terms with GEMM.
    return __fma_rn(x.z, n.z, __fma_rn(x.y, n.y, x.x*n.x));
}

__device__ Interval interval(const double* b, V3 o, V3 d, int fused) {
    const V3 k = read3(b);
    if (b[4] != 0.0) {
        const V3 r = sub(o, k);
        const double c = dot(r, r) - b[3]*b[3];
        const double a = dot(r, d);
        const double disc = a*a - c;
        if (!(disc >= 0.0)) return {INF, -INF};
        const double q = -(a + copysign(sqrt(disc), a));
        const double t = q != 0.0 ? c / q : 0.0;
        return {fmin(q, t), fmax(q, t)};
    }
    const double nd = plane_dot(d, k, fused), no = plane_dot(o, k, fused);
    if (nd < 0.0) return {(b[3] - no) / nd, INF};
    if (nd > 0.0) return {-INF, (b[3] - no) / nd};
    return no <= b[3] ? Interval{-INF, INF} : Interval{INF, -INF};
}

struct Contact { double t; int face; };
__device__ Contact intersect(Domain g, V3 o, V3 d, bool inside) {
    double lo = -INF, hi = INF;
    int low_face = 0, high_face = 0;
    for (int f = 0; f < g.count; ++f) {
        const Interval b = interval(g.row + 5*f, o, d, g.fused_plane_dot);
        if (b.lo > lo) { lo = b.lo; low_face = f; }
        if ((!inside || b.hi > g.leave_eps) && b.hi < hi) { hi = b.hi; high_face = f; }
    }
    if (inside) return {hi, high_face};
    return isfinite(lo) && lo > g.entry_eps && lo < hi ? Contact{lo, low_face} : Contact{INF, low_face};
}

__device__ V3 outward(Domain g, V3 p, int face) {
    const double* b = g.row + 5*face;
    const V3 axis = read3(b);
    return unit(b[4] != 0.0 ? sub(p, axis) : axis);
}

struct Interaction { V3 r, t; V3 incidence; double reflectance; };
__device__ Interaction interact(V3 d, V3 n, double eta) {
    const double cd = dot(d, n), raw = fabs(cd), ci = fmin(raw, 1.0);
    const V3 nn = cd < 0.0 ? n : scale(n, -1.0);
    const double eta2 = eta*eta, e = 1.0 / eta;
    // response130.prior divides by a host scalar, lowered by Torch CUDA to a reciprocal multiply.
    const double s = (1.0 - ci*ci) * (1.0 / eta2);
    const double ct = sqrt(fmax(1.0 - s, 0.0));
    const V3 r = unit(add(d, scale(nn, 2.0*ci)));
    const V3 t = unit(add(scale(d, e), scale(nn, e*ci - ct)));

    // geom121.fresnel uses the unclamped cosine and tensor eta. Importance is independent of K.
    const double physical_t = sqrt(fmax(1.0 - (1.0 - raw*raw) / eta2, 0.0));
    double f = 1.0;
    if (raw > 0.0 && (1.0 - raw*raw) < eta2) {
        const double rs = (raw - eta*physical_t) / (raw + eta*physical_t);
        const double rp = (eta*raw - physical_t) / (eta*raw + physical_t);
        f = fmin(fmax(0.5*(rs*rs + rp*rp), 0.0), 1.0);
    }
    return {r, t, {ci, ct, double(s >= 1.0)}, f};
}

struct Output {
    const int* ranks;
    const int* ends;
    const int* expected;
    double* event;
    long long* samples;
    int* faces;
    double* entry;
    long long lanes, total;
};

__device__ void put(Output w, int order, long long lane, V3 p, V3 d, V3 normal,
                    V3 attenuation, V3 incidence, double distance, int face) {
    const long long begin = order ? w.ends[order-1] : 0;
    const long long event = begin + w.ranks[(long long)order*w.lanes + lane] - 1;
    if (order >= w.expected[lane] || event < begin || event >= w.ends[order] || event >= w.total) __trap();
    double* row = w.event + 16*event;
    store3(row, p);
    store3(row + 3, d);
    store3(row + 6, normal);
    store3(row + 9, attenuation);
    store3(row + 12, incidence);
    row[15] = distance;
    w.samples[event] = lane;
    w.faces[event] = face;
}

template<bool emit>
__device__ int walk(Domain g, V3 o, V3 d, int order_limit, long long lane, Output out, int* attempted) {
    const Contact entry = intersect(g, o, d, false);
    if (!isfinite(entry.t)) { *attempted = 0; return 0; }
    V3 p = add(o, scale(d, entry.t));
    V3 n = outward(g, p, entry.face);
    Interaction k = interact(d, n, g.ior);
    if (emit) {
        put(out, 0, lane, p, k.r, n, {1.0,1.0,1.0}, k.incidence, 0.0, entry.face);
        store3(out.entry + 3*lane, k.t);
    }
    d = k.t;
    const double initial = 1.0 - k.reflectance;
    V3 imp{initial, initial, initial};
    const V3 sigma = read3(g.absorption);
    int rows = 1;
    *attempted = 1;
    double length = 0.0;
    for (int order = 1; order <= order_limit; ++order) {
        if (!(fmax(imp.x, fmax(imp.y, imp.z)) > g.stop)) break;
        *attempted = order + 1;
        const Contact next = intersect(g, p, d, true);
        if (!isfinite(next.t)) break;
        const V3 a{exp(-sigma.x*next.t), exp(-sigma.y*next.t), exp(-sigma.z*next.t)};
        p = add(p, scale(d, next.t));
        n = outward(g, p, next.face);
        k = interact(d, n, 1.0 / g.ior);
        length += next.t;
        if (emit) put(out, order, lane, p, k.t, n, a, k.incidence, length, next.face);
        imp = scale(mul(imp, a), k.reflectance);
        d = k.r;
        ++rows;
    }
    return rows;
}

extern "C" __global__ void count_events(
    const double* origin, const double* direction, const double* descriptor, const double* sigma,
    int* counts, int* attempted, long long lanes, int faces, int fused, int limit,
    double ior, double entry_eps, double leave_eps, double stop) {
    const long long lane = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    Domain g{descriptor, sigma, faces, fused, ior, entry_eps, leave_eps, stop};
    counts[lane] = walk<false>(g, read3(origin+3*lane), read3(direction+3*lane), limit, lane, {}, attempted+lane);
}

extern "C" __global__ void emit_events(
    const double* origin, const double* direction, const double* descriptor, const double* sigma,
    const int* ranks, const int* ends, const int* counts, double* event, long long* samples,
    int* faces_out, double* entry, long long lanes, int faces, int fused, int limit,
    double ior, double entry_eps, double leave_eps, double stop, long long total) {
    const long long lane = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    Domain g{descriptor, sigma, faces, fused, ior, entry_eps, leave_eps, stop};
    Output out{ranks, ends, counts, event, samples, faces_out, entry, lanes, total};
    int attempted;
    const int written = walk<true>(g, read3(origin+3*lane), read3(direction+3*lane), limit, lane, out, &attempted);
    if (written != counts[lane]) __trap();
}
