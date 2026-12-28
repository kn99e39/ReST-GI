// The link relation in kernels: tree, the rounds (ask, trace, settle), find, confirm and what keeps the rows of an update together. See links_kernels.py.
#include "../physical/shapes.cuh"

constexpr unsigned SPLIT = 1u << 31;    // in a leaf's sender address: the leaf is split further for its visibility (links_kernels.SPLIT)
constexpr unsigned CARRIED = 1u << 31;  // in a leaf's receiver address: its body has moved since the leaf was last evaluated, its numbers are those of an earlier pose (links_kernels.CARRIED)
constexpr unsigned ASKS = 1u << 30;     // in a pair's word (Links.mask): its segments are still to be traced. Bits 0 .. 24: the segments that do not pass; 25 .. 29: how many count at all
constexpr int WIDTH = 12;               // numbers of an entry (links_kernels.COLUMNS)
enum { FREE, GONE, AGAIN, FRESH, LOST, NEW, LOW, HIGH, MAYBE, ASKERS, QUEUE }; // Links.tally: how many there are of each (links_kernels.TALLY), then the pairs of the rounds
enum { KEEP, ANEW, DROP, EMPTY, OPEN, GIVEN };                                 // Links.state: what an edit asks of a leaf (find)
enum { LOOKED, AS_NOW, AS_BEFORE, ALL_MESHES, OTHER, BY_BOX, WITHIN, AFRESH, ROUNDS = 8 };     // Links.census (links_kernels.CENSUS): what sift and confirm did, then of every round
enum { PAIRS, ASKING, TRACED, STOPPED, WROTE, CUT, EACH };                       // these (links_kernels.EACH)

struct Patches {
    int NP, nz, nphi;                   // patches; rings and sectors of the direction bins
    int L, points;                      // the finest level of the tables, and how many points they have of a curved patch
    const int *surface, *row;           // of a patch: its surface; its row in ``bent``, or -1 on a plane
    const bool *loose;                  // of a patch: on a mesh and no parallelogram, so that the cells of its chart do not stand for its surface
    const real *area, *plane, *bent;    // plane [NP, 5, 3]: corner, edges, normal, tangent; bent [.., points, 3, 3]: point, normal, tangent
    const real *radius;                 // [.., elements]: how far from its centre a curved patch's element reaches, level by level
    const real *profile;                // null on uniform charts; else [NP, 2^(L + 1) - 1]: shares of the area, by level and column
    const real *projected;              // [nz]: projected solid angle of a bin of the ring
    const int *cover;                   // null without an exposure; else of a patch -1: exposed, -2: hidden, or its row in ``exposed``
    const bool *exposed;                // [.., grid, grid]
    int covers, grid;                   // patches that the exposure knows (the others are exposed)
    const bool *bends;                  // null, or of a patch: its normals turn, so that the light of a link lies unevenly over it (Links.fans)
};

struct Rules {                          // LinkRelation's
    real fine_s, fine_r;                // solid angles up to which a sender / a receiver element is fine enough
    int min_level, max_level, max_r, curve, vis_level, cover_level, side;       // side: a bundle has side x side segments
    int probe;                          // 0, or how many of a bundle's segments are traced first: the others only where those do not agree (links_kernels, ``probe``)
    int within;                         // whether a leaf within a body that moved is kept as long as its segments meet what they met (links_kernels, ``within``)
    const real *lobe_s, *lobe_r;        // null, or per surface
    real flat, cosine, small, inside;   // margins: heights over a plane, cosines, places along a segment, half size of a blocker
};

struct Links {
    int *codes, *data;                  // leaves [leaf_room, 2]: addresses of the two elements with a mark each (CARRIED, SPLIT), -1 for an empty row; entries [entry_room, WIDTH]
    int rows, count, leaf_room, entry_room;     // rows of leaves and entries in use before the update, and the room there is
    int *state, *free, *todo, *lost;    // of a leaf what the edit asks: KEEP .. GIVEN (OPEN: ``confirm`` decides). Lists: rows for
    int *maybe, *tally;                 // new leaves, leaves to evaluate again, places of entries that go, leaves for ``confirm``
    int *even, *odd;                    // [queue_room, 3]: pairs of the even and the odd rounds: the addresses of the elements, the leaf
    int queue_room;
    int *seen;                          // null (more than 16 segments a bundle), or of a leaf the segments that did not pass when it was last evaluated: bits 0 .. 15
                                        // before the rays (those that do not count, start or end on a covered point or meet a shape of closed form), bits 16 .. 31 after them
    int *mask;                          // of the pairs that a launch of a round works on: their words (ASKS)
    real *term;                         // and their closed forms
    int *asks;                          // those of them whose segments are to be traced (tally ASKERS: how many)
    int *census;                        // null, or counts for whoever wants to know what an update did
    int *fans;                          // null, or of an entry how its light lies over the receiver's element, [entry_room, 4]: a byte for each of 4 x 4 cells (cell 4 i + j: byte j of
                                        // number i), the light of the segment that starts there as a share of the largest, in 255ths. All zero where the receiver does not bend: evenly
};

struct Movers {                         // the shapes that are not of the body that stands: they have moved or were placed anew (links_kernels, shapes.Shapes.moved)
    int count, forms;                   // how many; whether one of them is of closed form
    const real *reach;                  // [count, 6]: a box in the world, least and largest, that holds each one as it stood and as it stands
    long long now, before;              // those that are meshes, for a ray in the world: as they stand, and as they stood; 0: none is
};

struct Meshes {                         // the blockers that are meshes (shapes.Shapes.largest)
    int count;
    const int *large;                   // their numbers among the shapes, those with the largest boxes first
};

struct Roots {                          // the pairs of patches of which one has moved
    const int *receivers, *senders;     // those on moved surfaces first
    int nr, ns, mr, ms, r0;             // their numbers, and of the moved ones; the receivers' first level
    const bool *convex;                 // of a surface: no point of it sees another one
    const int *body;                    // null, or Moves.body: surfaces that have moved as one body keep their leaves
};

// ------------------------------------------------------------------------------------------------- elements
struct Place { int l, i, j; };          // an element of a patch: its level and its cell along u and v
FN int pack(int p, Place a) { return (p << 15) | (a.l << 12) | (a.i << 6) | a.j; }
FN int patch(unsigned code) { return (code >> 15) & 0xffff; }
FN Place child(Place a, int q) { return {a.l + 1, a.i << 1 | q >> 1, a.j << 1 | (q & 1)}; }
FN Place place(unsigned code) { return {int((code >> 12) & 7), int((code >> 6) & 63), int(code & 63)}; }

struct Side { int p, surface, row, cover; bool loose; real area; vec o, u, v, n, t; };      // one end of a link: its patch
FN Side side(const Patches &P, int p) {
    const real *x = P.plane + p * 15;
    return {p, P.surface[p], P.row[p], P.cover && p < P.covers ? P.cover[p] : -1, P.loose[p], P.area[p], at(x), at(x + 3), at(x + 6), at(x + 9), at(x + 12)};
}

struct Cell { vec o, a, b, w; };        // corner, edges along u and v, twist (the corner opposite is o + a + b + w)
struct Element { Cell c; vec x, n, t; };        // and centre, normal, tangent
FN vec mean(const Cell &c) { return c.o + .5_r * (c.a + c.b) + .25_r * c.w; }
FN Cell turned(const real *m, const Cell &c) { return {carry(m, c.o), turn(m, c.a), turn(m, c.b), turn(m, c.w)}; }

FN Element element(const Patches &P, const Side &q, Place a, bool whole = true) {
    if (q.row < 0) {
        const real h = 1_r / (1 << a.l);
        const vec u = h * q.u, v = h * q.v, o = q.o + real(a.i) * u + real(a.j) * v;
        return {{o, u, v, {0, 0, 0}}, o + .5_r * (u + v), q.n, q.t};
    }
    const int N = (1 << P.L) + 1, step = 1 << (P.L - a.l), corner = a.i * step * N + a.j * step;
    const real *x = P.bent + size_t(q.row) * P.points * 9, *middle = x + (a.l < P.L ? corner + (step >> 1) * (N + 1) : N * N + (a.i << P.L) + a.j) * 9;
    Element e = {{}, at(middle), at(middle + 3), at(middle + 6)};
    if (whole) {
        const vec o = at(x + corner * 9), v = at(x + (corner + step) * 9), u = at(x + (corner + step * N) * 9), far = at(x + (corner + step * (N + 1)) * 9);
        e.c = {o, u - o, v - o, far - u - v + o};
    }
    return e;
}

// A point of a patch's surface with its frame, at the place (fu, fv) of an element. On a curved patch it is the middle of the cell of the tables that
// holds the place, two levels under the element where they reach that far: a point of the surface, not of the flat cell that stands for the element
struct Spot { vec x, n, t; };
FN Spot spot(const Patches &P, const Side &q, Place a, real fu, real fv) {
    if (q.row < 0) {
        const real h = 1_r / (1 << a.l);
        return {q.o + ((a.i + fu) * h) * q.u + ((a.j + fv) * h) * q.v, q.n, q.t};
    }
    const int l = least(a.l + 2, P.L), n = 1 << (l - a.l), i = a.i * n + int(fu * n), j = a.j * n + int(fv * n), N = (1 << P.L) + 1, step = 1 << (P.L - l);
    const real *x = P.bent + (size_t(q.row) * P.points + (l < P.L ? (i * step + step / 2) * N + j * step + step / 2 : N * N + (i << P.L) + j)) * 9;
    return {at(x), at(x + 3), at(x + 6)};
}

FN real share(const Patches &P, const Side &q, Place a) {       // of the patch's area
    const real h = 1_r / (1 << a.l);
    return P.profile ? h * P.profile[q.p * ((2 << P.L) - 1) + (1 << a.l) - 1 + a.i] : h * h;
}

FN real radius(const Patches &P, const Side &q, Place a) { return P.radius[size_t(q.row) * (((4 << 2 * P.L) - 1) / 3) + ((1 << 2 * a.l) - 1) / 3 + (a.i << a.l) + a.j]; }

// A cell that holds an element, and how far a point of the element can lie outside the hull of the cell's corners: nothing on a plane; twice the way
// from the centre to the corners' mean on a sphere (about the sagitta). A loose element is held by a ball around its centre
struct Bound { Cell c; real more; };
FN Bound bound(const Patches &P, const Side &q, const Element &e, Place a) {
    if (q.loose) return {{e.x, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, radius(P, q, a)};
    return {e.c, q.row < 0 ? 0_r : 2 * norm(mean(e.c) - e.x)};
}

// ------------------------------------------------------------------------------------------------- what stands in the way
struct Segment { real fu, fv, gu, gv; };        // one of a link's bundle: its ends in the receiver element and in the sender element
FN Segment segment(int q, int side) {
    const int p = (7 * q + 3) % (side * side);
    const real h = 1_r / side;
    return {(q / side + .5_r) * h, (q % side + .5_r) * h, (p / side + .5_r) * h, (p % side + .5_r) * h};
}
FN vec point(const Cell &c, real u, real v) { return c.o + u * c.a + v * c.b + (u * v) * c.w; }

FN bool covered(const Patches &P, const Side &q, Place a, real fu, real fv) {
    if (q.cover < 0) return q.cover == -2;
    const real h = real(P.grid) / (1 << a.l);
    const int iu = least(int((a.i + fu) * h), P.grid - 1), iv = least(int((a.j + fv) * h), P.grid - 1);
    return !P.exposed[(size_t(q.cover) * P.grid + iu) * P.grid + iv];
}

FN bool beyond(real po, real pa, real pb, real pw, real pe, real qo, real qa, real qb, real qw, real qe, real half) {
    const real p1 = po + pa, p2 = po + pb, p3 = p1 + pb + pw, q1 = qo + qa, q2 = qo + qb, q3 = q1 + qb + qw;
    return least(least(least(po, p1), least(p2, p3)) - pe, least(least(qo, q1), least(q2, q3)) - qe) >= half
        || most(most(most(po, p1), most(p2, p3)) + pe, most(most(qo, q1), most(q2, q3)) + qe) <= -half;
}
// whether one of the shape's face planes lies between it and the two elements, in its frame, to which m leads: no segment meets it then
FN bool apart(const real *m, int kind, const Bound &x, const Bound &y) {
    const Cell p = turned(m, x.c), q = turned(m, y.c);
    const real bp = x.more, bq = y.more, sx = norm({m[0], m[1], m[2]}), sy = norm({m[4], m[5], m[6]}), sz = norm({m[8], m[9], m[10]});
    return beyond(p.o.x, p.a.x, p.b.x, p.w.x, bp * sx, q.o.x, q.a.x, q.b.x, q.w.x, bq * sx, 1)
        || beyond(p.o.y, p.a.y, p.b.y, p.w.y, bp * sy, q.o.y, q.a.y, q.b.y, q.w.y, bq * sy, 1)
        || beyond(p.o.z, p.a.z, p.b.z, p.w.z, bp * sz, q.o.z, q.a.z, q.b.z, q.w.z, bq * sz, kind == RECT ? 0 : 1);
}

struct Pair { Side r, s; Place at_r, at_s; Element er, es; };             // the two ends of a link
FN Pair pair(const Patches &P, int rp, Place at_r, int sp, Place at_s) {
    const Side r = side(P, rp), s = side(P, sp);
    return {r, s, at_r, at_s, element(P, r, at_r), element(P, s, at_s)};
}

// the segments of a bundle that meet a shape of closed form, to whose frame m leads, as a bit mask
FN unsigned stopped(const Patches &P, const Rules &R, int kind, const real *m, const Pair &e, unsigned known = 0) {
    const Cell p = turned(m, e.er.c), q = turned(m, e.es.c);
    for (int k = 0; k < R.side * R.side; ++k) {
        if (known >> k & 1) continue;
        const Segment g = segment(k, R.side);
        const vec x = e.r.loose ? carry(m, spot(P, e.r, e.at_r, g.fu, g.fv).x) : point(p, g.fu, g.fv), y = e.s.loose ? carry(m, spot(P, e.s, e.at_s, g.gu, g.gv).x) : point(q, g.gu, g.gv);
        if (meets(kind, x, y - x, R.small, R.inside)) known |= 1u << k;
    }
    return known;
}

// the segments of a link that do not pass, as a bit mask: those that start or end on a covered point, and those that meet a blocker of closed form
// (convex or flat: it hides none of its own links). out: those that are not asked
FN unsigned blocked(const Patches &P, const Rules &R, const Shapes &B, const Pair &e, unsigned out) {
    const int S = R.side * R.side;
    if (e.r.cover != -1 || e.s.cover != -1)
        for (int k = 0; k < S; ++k) {
            const Segment g = segment(k, R.side);
            if (covered(P, e.r, e.at_r, g.fu, g.fv) || covered(P, e.s, e.at_s, g.gu, g.gv)) out |= 1u << k;
        }
    const Bound x = bound(P, e.r, e.er, e.at_r), y = bound(P, e.s, e.es, e.at_s);
    for (int b = 0; b < B.count && out != (1u << S) - 1; ++b) {
        const int kind = B.kind[b], own = B.surface[b];
        if (kind == MESH || own == e.r.surface || own == e.s.surface) continue;
        const real *m = B.into + 12 * b;
        if (!apart(m, kind, x, y)) out = stopped(P, R, kind, m, e, out);
    }
    return out;
}

// Meshes hide also what is on themselves. A ray a segment asks all of them (``hidden``), where the bundle comes near to one at all (``beside``). The
// segments start and end on the surfaces themselves
FN bool beside(const Patches &P, const Shapes &B, const Meshes &G, const Pair &e) {
    const Bound x = bound(P, e.r, e.er, e.at_r), y = bound(P, e.s, e.es, e.at_s);
    for (int k = 0; k < G.count; ++k)                                       // (the largest first: a room's walls hold every bundle)
        if (!apart(B.into + 12 * G.large[k], MESH, x, y)) return true;
    return false;
}
// whether the meshes ``what`` stop segment k of a link (what is alive across a ray is stored and loaded again: so the segment is made from the addresses here)
FN bool stops(const Patches &P, const Rules &R, unsigned long long what, int rp, Place at_r, int sp, Place at_s, int k) {
    const Segment g = segment(k, R.side);
    const vec x = spot(P, side(P, rp), at_r, g.fu, g.fv).x, way = spot(P, side(P, sp), at_s, g.gu, g.gv).x - x;
    const real rest = 1e-4_r / most(norm(way), 1e-30_r);
    return rest < .5_r && !passes(what, x, way, rest, 1 - rest);
}
FN unsigned stopped_by(const Patches &P, const Rules &R, unsigned long long what, int rp, Place at_r, int sp, Place at_s, unsigned asked) {       // of the asked segments
    unsigned out = 0;
    for (int k = 0; k < R.side * R.side; ++k)
        if ((asked >> k & 1) && stops(P, R, what, rp, at_r, sp, at_s, k)) out |= 1u << k;
    return out;
}
// With Rules.probe some of the asked segments are traced first, spread over the bundle (every (side + 1)-th): where all of them pass, or none, the others
// are taken to do the same, and they are traced where those do not agree. A rule of the relation: a build and an update follow it alike. Returns the
// segments to trace first, 0 where the rule does not apply: fewer than two of them are asked, or no others
FN unsigned probes(const Rules &R, unsigned asked) {
    const int S = R.side * R.side;
    unsigned first = 0;
    for (int j = 0; j < R.probe && j < S; ++j) first |= 1u << (j * (R.side + 1) + R.side - 1) % S;
    first &= asked;
    return __popc(first) >= 2 && first != asked ? first : 0;
}
// known: the segments that do not pass anyway. rays: counts those that were traced
FN unsigned hidden(const Patches &P, const Rules &R, const Shapes &B, int rp, Place at_r, int sp, Place at_s, unsigned known, int &rays) {
    const unsigned all = (1u << R.side * R.side) - 1, first = probes(R, ~known & all);
    unsigned asked = ~known & all;
    if (first) {
        const unsigned met = stopped_by(P, R, B.meshes, rp, at_r, sp, at_s, first);
        rays += __popc(first);
        if (!met) return known;
        if (met == first) return all;
        known |= met, asked &= ~first;
    }
    rays += __popc(asked);
    return known | stopped_by(P, R, B.meshes, rp, at_r, sp, at_s, asked);
}
// The same for a leaf between surfaces that stand, of which an edit has changed nothing but the place of meshes (M): what its segments met when they were last
// traced (was) still holds for all meshes that stand. A segment that passed passes unless a moved mesh stops it now; one that was stopped is stopped unless a moved
// mesh stopped it as it stood: only then all meshes are asked. The moved meshes alone are few and small: a ray that asks them costs a third of one that asks all.
// (The rays are traced at one place of the text, first those of all segments, then those that ask all meshes: lanes that stand at different places wait for each other)
FN unsigned renewed(const Patches &P, const Rules &R, const Shapes &B, const Movers &M, int rp, Place at_r, int sp, Place at_s, unsigned asked, unsigned was, int *rays) {
    const int S = R.side * R.side;
    unsigned out = asked & was, doubt = 0;
    for (int i = 0; i < 2 * S; ++i) {
        const int k = i < S ? i : i - S;
        const bool second = i >= S, stood = was >> k & 1;
        if (!((second ? doubt : asked) >> k & 1)) continue;
        ++rays[second ? 2 : stood];
        const bool met = stops(P, R, second ? B.meshes : stood ? M.before : M.now, rp, at_r, sp, at_s, k);
        if (second) out &= met ? ~0u : ~(1u << k);
        else if (stood) doubt |= met ? 1u << k : 0u;
        else out |= met ? 1u << k : 0u;
    }
    return out;
}

// A link's segments as ``hidden`` traces them, in the world; and whether one of them meets the box of a mesh, to whose frame m leads: no other segment
// can meet the mesh
struct Segments { vec from[25], way[25]; };
FN void segments(const Patches &P, const Rules &R, const Pair &e, Segments &s) {
    for (int k = 0; k < R.side * R.side; ++k) {
        const Segment g = segment(k, R.side);
        s.from[k] = spot(P, e.r, e.at_r, g.fu, g.fv).x;
        s.way[k] = spot(P, e.s, e.at_s, g.gu, g.gv).x - s.from[k];
    }
}
// how far an element reaches from its centre at most
FN real reach(const Element &e, const Bound &b) {
    const vec o = b.c.o - e.x;
    return most(most(norm(o), norm(o + b.c.a)), most(norm(o + b.c.b), norm(o + b.c.a + b.c.b + b.c.w))) + b.more;
}
// whether the segment from a to b comes within r (a length of the world) of the box of the frame to which m leads; the box is taken larger by r along its axes
FN bool passing(const real *m, vec a, vec b, real r) {
    const vec x = carry(m, a), d = turn(m, b - a);
    const real h[3] = {1 + r * norm(at(m)), 1 + r * norm(at(m + 4)), 1 + r * norm(at(m + 8))}, xs[3] = {x.x, x.y, x.z}, ds[3] = {d.x, d.y, d.z};
    real near = 0, far = 1;
    for (int k = 0; k < 3; ++k) {
        if (fabs(ds[k]) < 1e-30_r) {
            if (fabs(xs[k]) > h[k]) return false;
            continue;
        }
        const real t0 = (-h[k] - xs[k]) / ds[k], t1 = (h[k] - xs[k]) / ds[k];
        near = most(near, least(t0, t1)), far = least(far, most(t0, t1));
        if (near > far) return false;
    }
    return true;
}
FN bool crossing(const Rules &R, const real *m, const Segments &s) {
    for (int k = 0; k < R.side * R.side; ++k)
        if (meets(BOX, carry(m, s.from[k]), turn(m, s.way[k]), 0, 1)) return true;
    return false;
}

// The hull of two boxes, as a box that goes from the first to the second: its centre and half size at the first one and how they change on the way
struct Sweep { real c[3], h[3], d[3], g[3]; };
FN Sweep sweep(const real *p, const real *q) {
    Sweep s;
    for (int k = 0; k < 3; ++k) {
        s.c[k] = .5_r * (p[k] + p[k + 3]), s.h[k] = .5_r * (p[k + 3] - p[k]);
        s.d[k] = .5_r * (q[k] + q[k + 3]) - s.c[k], s.g[k] = .5_r * (q[k + 3] - q[k]) - s.h[k];
    }
    return s;
}
// whether it meets a box (least and largest): somewhere on the way the centres are no farther apart than the half sizes together, along every axis
FN bool meets(const Sweep &s, const real *box) {
    real near = 0, far = 1;
    for (int k = 0; k < 3; ++k) {
        const real x = s.c[k] - .5_r * (box[k] + box[k + 3]), H = s.h[k] + .5_r * (box[k + 3] - box[k]);
        const real p[2] = {s.d[k] - s.g[k], -s.d[k] - s.g[k]}, q[2] = {H - x, H + x};         // t p <= q, both
        for (int a = 0; a < 2; ++a) {
            if (p[a] > 0) far = least(far, q[a] / p[a]);
            else if (p[a] < 0) near = most(near, q[a] / p[a]);
            else if (q[a] < 0) return false;
        }
    }
    return near <= far;
}

// ------------------------------------------------------------------------------------------------- the entries of a link
FN real edge(vec n, vec a, vec b) {
    const vec c = cross(a, b);
    const real s = norm(c);
    return dot(c, n) * atan2(s, dot(a, b)) / most(s, 1e-30_r);
}
// projected solid angle of a quadrilateral over the plane with the normal n (links.polygon_projected); its corners as seen from the point
FN real polygon(vec n, const vec (&V)[4], real tolerance) {
    real total = 0;
    vec E = {0, 0, 0}, N = {0, 0, 0};
    bool leaves = false, enters = false;
    for (int k = 0; k < 4; ++k) {
        const vec a = V[k], b = V[(k + 1) & 3];
        const real ha = dot(a, n), hb = dot(b, n), den = ha - hb;
        const bool up = ha > -tolerance, next = hb > -tolerance;
        if (!up && !next) continue;
        const vec X = a + between(ha / (fabs(den) < 1e-30_r ? 1_r : den), 0_r, 1_r) * (b - a);          // where the edge crosses the horizon
        total += edge(n, up ? a : X, next ? b : X);
        if (up && !next) E = X, leaves = true;
        if (!up && next) N = X, enters = true;
    }
    if (leaves && enters) total += edge(n, E, N);
    return fabs(total) * .5_r;
}

// projected solid angle of an element of patch s at the centre of another one. A curved element is taken as its chart cells at level ``curve``,
// flat quadrilaterals, each one counted where it faces the point and scaled to the area of the surface it stands for
FN real solid_angle(const Patches &P, const Rules &R, const Element &er, const Side &s, const Element &es, Place a) {
    if (s.row < 0) {
        const vec o = es.c.o - er.x, V[4] = {o, o + es.c.a, o + es.c.a + es.c.b + es.c.w, o + es.c.b};
        return polygon(er.n, V, R.flat);
    }
    const int shift = a.l < R.curve ? R.curve - a.l : 0, n = 1 << shift;
    real total = 0;
    for (int k = 0; k < n * n; ++k) {
        const Place c = {a.l + shift, (a.i << shift) + (k >> shift), (a.j << shift) + (k & (n - 1))};
        const Cell e = shift ? element(P, s, c).c : es.c;
        const vec o = e.o - er.x, V[4] = {o, o + e.a, o + e.a + e.b + e.w, o + e.b}, normal = cross(V[2] - V[0], V[3] - V[1]);
        if (!(dot(V[0] + V[1] + V[2] + V[3], normal) * (dot(normal, es.n) < 0 ? -1 : 1) < 0)) continue;
        total += polygon(er.n, V, R.flat) * (s.area * share(P, s, c)) / most(.5_r * norm(normal), 1e-30_r);
    }
    return total;
}

// How much of the sender element's radiance the receiver element takes, in closed form: the projected solid angle of the sender element as the receiver
// element's centre sees it, whose light stands for that of the whole element. It does not where the element is too large for that as the sender sees
// it and its splits have come to their end: a small thing close above the middle of a large patch would send the patch many times its own light.
// There a sender whose whole patch is much smaller than the element asks from its own centre how much of its light the element takes. (Not the elements of a
// larger patch: they share the view of the receiver's centre among them, so that their sum is exact there)
FN real closed(const Patches &P, const Rules &R, const Pair &e) {
    const vec d = e.es.x - e.er.x;
    const real small = e.s.area * share(P, e.s, e.at_s), wide = e.r.area * share(P, e.r, e.at_r);
    if (!(4 * e.s.area < wide && wide / (dot(d, d) + wide / PI) > R.fine_r)) return solid_angle(P, R, e.er, e.s, e.es, e.at_s);
    return e.r.row < 0 && !(dot(d, e.er.n) > 0) ? 0_r : solid_angle(P, R, e.es, e.r, e.er, e.at_r) * (small / wide);
}

// The same where an element is loose, from the segments of the link: the mean over them of the cosines at both ends over the squared distance (times the
// sender's area). To the squared distance comes the part of both areas that a segment stands for, over pi, so that a short one does not claim more
// light than there is. 0: the two ends do not face each other
FN real joined(const Rules &R, const Spot &x, const Spot &y, real areas) {
    const vec d = y.x - x.x;
    const real up = dot(d, x.n), down = -dot(d, y.n), r2 = dot(d, d);
    return up > R.flat && down > R.flat ? up * down / (r2 * (r2 + areas / (R.side * R.side * PI))) : 0_r;
}
FN real areas(const Patches &P, const Pair &e) { return e.r.area * share(P, e.r, e.at_r) + e.s.area * share(P, e.s, e.at_s); }
FN unsigned averted(const Patches &P, const Rules &R, const Pair &e) {        // the segments whose ends do not face each other
    const real both = areas(P, e);
    unsigned out = 0;
    for (int k = 0; k < R.side * R.side; ++k) {
        const Segment g = segment(k, R.side);
        if (!(joined(R, spot(P, e.r, e.at_r, g.fu, g.fv), spot(P, e.s, e.at_s, g.gu, g.gv), both) > 0)) out |= 1u << k;
    }
    return out;
}

FN int bits(real x) { return __float_as_int(float(x)); }

// The entries of a link: its term over the direction bins of the footprint, a box of the element's solid angle around its direction in the (cos,
// azimuth) plane (links.LinkRelation._emit). The rows are counted first and taken at once. term: the closed form, times the visible share; of a link
// with a loose element it is found here, from the segments that are not in ``out``; its direction is that between the mean ends of these segments, in the
// frames at the ends of the one that carries most. The light of the single segments, which start side by side all over the receiver's element, is kept where the receiver bends (fans)
FN void write(const Patches &P, const Rules &R, const Links &l, const Pair &e, real term, unsigned out, int leaf) {
    const real area = e.s.area * share(P, e.s, e.at_s);
    Spot x = {e.er.x, e.er.n, e.er.t}, y = {e.es.x, e.es.n, e.es.t};
    const bool loose = e.r.loose || e.s.loose, bends = l.fans && P.bends[e.r.p];
    int fan[4] = {0, 0, 0, 0};
    if (loose || bends) {
        const real both = areas(P, e);
        vec from = {0, 0, 0}, to = {0, 0, 0};
        real sum = 0, top = 0, largest = 0, light[25];
        for (int k = 0; k < R.side * R.side; ++k) {
            light[k] = 0;
            if (out >> k & 1) continue;
            const Segment g = segment(k, R.side);
            const Spot a = spot(P, e.r, e.at_r, g.fu, g.fv), b = spot(P, e.s, e.at_s, g.gu, g.gv);
            const real w = joined(R, a, b, both);
            sum += w, from = from + w * a.x, to = to + w * b.x;
            light[k] = w, largest = most(largest, w);
            if (loose && w * (1 - 1e-4_r * k) > top) top = w * (1 - 1e-4_r * k), x = a, y = b;          // (of equal ones the first)
        }
        if (loose) {
            if (!(sum > 0)) return;
            x.x = 1 / sum * from, y.x = 1 / sum * to;
            term = area * sum / (R.side * R.side);
        }
        if (bends && largest > 0) for (int k = 0; k < 16; ++k) fan[k >> 2] |= int(light[k] / largest * 255 + .5_r) << 8 * (k & 3);
    }
    const real G = term * share(P, e.r, e.at_r);
    if (!(term > 1e-12_r) || !(G > 0)) return;
    const Side &r = e.r, &s = e.s;
    const Place at_r = e.at_r, at_s = e.at_s;
    const int nz = P.nz, nphi = P.nphi, NB = nz * nphi;
    const vec bx = cross(x.n, x.t), by = cross(y.n, y.t), d = y.x - x.x;
    const real r2 = dot(d, d);
    const vec way = 1 / most(real(sqrt(r2)), 1e-30_r) * d;
    const real cy = -dot(way, y.n), omega = most(cy, .05_r) * area / (r2 + area / PI);
    // the direction's place in the sender's bin (carrier.direction_coords of the direction away from the sender; 0 - x: along the normal, where
    // there is no azimuth, both numbers are +0)
    const real zs = between(cy, 0_r, 1_r), ps = (real(atan2(0 - dot(way, by), 0 - dot(way, y.t))) + PI) / (2 * PI) * nphi;
    const int ring = between(int(zs * nz), 0, nz - 1), sector = between(int(floor(ps)), 0, nphi - 1);
    const real low = real(ring) / nz, high = real(ring + 1) / nz, zzs = between((zs * zs - low * low) / (high * high - low * low), 0_r, 1_r), pps = between(ps - sector, 0_r, 1_r);
    // the footprint, and the rings and sectors that it reaches
    const real z = between(dot(way, x.n), 0_r, 1_r), phf = (real(atan2(dot(way, bx), dot(way, x.t))) + PI) / (2 * PI);
    const real ap = least(real(sqrt(omega)) / 2 / most(real(sqrt(most(1 - z * z, 0_r))), .05_r) / (2 * PI), real(nphi - 1) / (2 * nphi)), az = omega / (4 * ap * 2 * PI);
    const real lo = between(z - az, 0_r, 1_r), hi = between(z + az, 0_r, 1_r), whole = hi * hi - lo * lo;
    const int c0 = between(int(lo * nz), 0, nz - 1), c1 = between(int(hi * nz), 0, nz - 1), t0 = int(floor((phf - ap) * nphi)), t1 = int(floor((phf + ap) * nphi));
    int row = 0, end = 0, *to = nullptr;
    for (int pass = 0; pass < 2; ++pass) {
        for (int t = t0; t <= t1; ++t)
            for (int c = c0; c <= c1; ++c) {
                const real z0 = real(c) / nz, z1 = real(c + 1) / nz, zlo = most(lo, z0), zhi = least(hi, z1);
                const real fz = whole > 0 ? (zhi > zlo ? most(zhi * zhi - zlo * zlo, 0_r) / whole : 0_r) : 1_r;         // no height: the direction's own ring
                const real e0 = real(t) / nphi, plo = most(phf - ap, e0), phi = least(phf + ap, e0 + 1_r / nphi), f = fz * (most(phi - plo, 0_r) / (2 * ap));
                if (!(f > 1e-6_r)) continue;
                if (!pass) { ++end; continue; }
                const int k = row < l.tally[LOST] ? l.lost[row] : l.count + row - l.tally[LOST];        // places of dropped entries first
                ++row;
                if (k >= l.entry_room) continue;                                                        // (the host sees that it is too little)
                const real measure = z1 * z1 - z0 * z0;
                to = l.data + size_t(k) * WIDTH;
                to[0] = r.p * NB + c * nphi + (t % nphi + nphi) % nphi;
                to[1] = s.p * NB + ring * nphi + sector;
                to[2] = at_r.l << 16 | at_r.i << 8 | at_r.j;
                to[3] = at_s.l << 16 | at_s.i << 8 | at_s.j;
                to[4] = leaf;
                to[5] = bits(G * f / P.projected[c]);
                to[6] = bits(between(((zhi * zhi + zlo * zlo) / 2 - z0 * z0) / measure, 0_r, 1_r));
                to[7] = bits(most((zhi * zhi - zlo * zlo) / measure / 2, 0_r));
                to[8] = bits(between(((plo + phi) / 2 - e0) * nphi, 0_r, 1_r));
                to[9] = bits(most((phi - plo) * nphi / 2, 0_r));
                to[10] = bits(zzs);
                to[11] = bits(pps);
                if (l.fans) for (int a = 0; a < 4; ++a) l.fans[4 * size_t(k) + a] = fan[a];
            }
        if (!pass) {
            if (!end) return;
            row = atomicAdd(l.tally + NEW, end);
        }
    }
}

// ------------------------------------------------------------------------------------------------- the way through a link's tree of splits
struct Choice { bool leaf, split_r, split_s; real size_r, size_s; };

FN real limit(const Rules &R, const Side &r, const Side &s) {   // the solid angle up to which a sender element is fine enough
    const real a = R.lobe_s ? R.fine_s * R.lobe_s[s.surface] : R.fine_s;
    return R.lobe_r ? least(a, R.fine_s * R.lobe_r[r.surface]) : a;
}

// What becomes of a pair for its geometry (links.LinkRelation._decide): it is a leaf, one of its elements is split, or it is dropped. sizes: solid
// angles of the receiver and of the sender from the other one
FN Choice choice(const Patches &P, const Rules &R, const Side &r, const Side &s, const Element &x, const Element &y, Place at_r, Place at_s, real fine) {
    const real ar = r.area * share(P, r, at_r), as = s.area * share(P, s, at_s);
    const vec d = y.x - x.x;
    const real r2 = dot(d, d), rise = dot(d, x.n), fall = -dot(d, y.n), slope = norm(cross(x.n, y.n));
    Choice c = {false, false, false, ar / (r2 + ar / PI), as / (r2 + as / PI)};
    if (r.row < 0 && s.row < 0 && (rise + real(sqrt(as)) * slope <= R.flat || fall + real(sqrt(ar)) * slope <= R.flat)) return c;       // behind each other's plane
    const bool need_s = (c.size_s > fine || at_s.l < R.min_level) && at_s.l < R.max_level, need_r = c.size_r > R.fine_r && at_r.l < R.max_r;
    c.split_s = need_s && (c.size_s >= c.size_r || !need_r);
    c.split_r = need_r && !c.split_s;
    c.leaf = !c.split_s && !c.split_r && (s.row >= 0 || fall > R.cosine * real(sqrt(r2)));
    return c;
}

// Depth first: the elements it is at; for every split on the way the child (two bits, the deepest split lowest) and whether it was the receiver's.
struct Walk {
    Place r, s;
    unsigned path, side;
    int depth;
    FN Walk(Place r, Place s) : r(r), s(s), path(0), side(0), depth(0) {}
    // on to the first child of a split, else to the next sibling of the deepest split that has one left. Whether there is a next pair
    FN bool step(bool split_r, bool split_s) {
        if (split_r || split_s) {
            Place &x = split_r ? r : s;
            x = child(x, 0);
            path <<= 2, side = side << 1 | split_r, ++depth;
            return true;
        }
        const int up = least((__ffs(~path) - 1) >> 1, depth), up_r = __popc(side & ((1u << up) - 1)), up_s = up - up_r;     // splits that are done
        depth -= up;
        if (!depth) return false;
        path >>= 2 * up, side >>= up;
        const int q = (path & 3) + 1;
        ++path;
        r = {r.l - up_r, r.i >> up_r, r.j >> up_r}, s = {s.l - up_s, s.i >> up_s, s.j >> up_s};
        Place &x = side & 1 ? r : s;
        x.i = (x.i & ~1) | q >> 1, x.j = (x.j & ~1) | (q & 1);
        return true;
    }
};

// ------------------------------------------------------------------------------------------------- the kernels
// root links -> geometry leaves, in the rows that dropped leaves have left, then behind the others. The number of a root link: ``first`` + lane
KERNEL tree(unsigned n, Patches P, Rules R, Roots q, Links l, long long first) {
    LANE(n);
    const long long item = first + lane, m = 1 << 2 * q.r0, pair = item / m, ahead = (long long)q.mr * q.ns;
    const int cell = int(item % m), rp = pair < ahead ? q.receivers[pair / q.ns] : q.receivers[q.mr + (pair - ahead) / q.ms], sp = q.senders[pair < ahead ? pair % q.ns : (pair - ahead) % q.ms];
    const Side r = side(P, rp), s = side(P, sp);
    if (rp == sp || (r.surface == s.surface && q.convex[r.surface]) || (q.body && q.body[r.surface] == q.body[s.surface])) return;
    const real fine = limit(R, r, s);
    const int spare = l.tally[FREE];
    Walk w({q.r0, cell >> q.r0, cell & ((1 << q.r0) - 1)}, {0, 0, 0});
    Choice c;
    do {
        c = choice(P, R, r, s, element(P, r, w.r, false), element(P, s, w.s, false), w.r, w.s, fine);
        if (c.leaf) {
            const int k = atomicAdd(l.tally + FRESH, 1), row = k < spare ? l.free[k] : l.rows + k - spare;
            if (row < l.leaf_room) l.codes[2 * row] = pack(rp, w.r), l.codes[2 * row + 1] = pack(sp, w.s);
        }
    } while (w.step(c.split_r, c.split_s));
}

// Geometry leaves -> their entries, in rounds. A round tests every pair's segments against the blockers and writes the pair's entries or, where it is
// seen in part, puts its children into the queue of the next round. The first round takes the leaves to evaluate again, then the new ones. A round is three
// kernels over its pairs (the lanes of a launch take those from ``first`` on), so that the one with the rays holds nothing else: in a kernel with rays all that
// is computed beside them costs several times its price elsewhere, and lanes that have no ray to trace keep those beside them waiting (measured on a room of
// 19 M leaves, experiments/coflo150b/links_probe.py: one kernel for all of it took 31 ms for 3.7 M pairs, of which their rays were 10)
FN int pairs(const Links &l, int round) { return round ? least(l.tally[QUEUE + round], l.queue_room) : l.tally[AGAIN] + l.tally[FRESH]; }
struct Item { int leaf; unsigned a, b; };       // a pair of a round: its leaf and the addresses of its elements
FN Item item(const Links &l, int round, int at) {
    if (round) {
        const int *from = (round & 1 ? l.odd : l.even) + 3 * size_t(at);
        return {from[2], unsigned(from[0]), unsigned(from[1])};
    }
    const int spare = l.tally[FREE], k = at - l.tally[AGAIN], leaf = k < 0 ? l.todo[at] : k < spare ? l.free[k] : l.rows + k - spare;
    if (leaf >= l.leaf_room) return {leaf, 0, 0};                           // (the host sees that the room is too little)
    return {leaf, unsigned(l.codes[2 * size_t(leaf)]) & ~CARRIED, unsigned(l.codes[2 * size_t(leaf) + 1]) & ~SPLIT};
}
FN void count(const Links &l, int what, int n) { if (l.census && n) atomicAdd(l.census + what, n); }

// ask: what of a pair needs no ray. Its closed form, the segments that do not count or do not pass anyway, and whether the others are to be traced
KERNEL ask(unsigned n, Patches P, Rules R, Shapes B, Meshes G, Links l, int round, int first) {
    LANE(n);
    const int at = first + lane, S = R.side * R.side;
    if (at >= pairs(l, round)) return;
    const Item it = item(l, round, at);
    const unsigned all = (1u << S) - 1;
    unsigned word = all;                                                    // (no leaf: nothing passes)
    real term = 0;
    if (it.leaf < l.leaf_room) {
        const Pair e = pair(P, patch(it.a), place(it.a), patch(it.b), place(it.b));
        if (!round || choice(P, R, e.r, e.s, e.er, e.es, e.at_r, e.at_s, limit(R, e.r, e.s)).leaf) {
            const bool loose = e.r.loose || e.s.loose, can = e.at_s.l < R.vis_level || e.at_r.l < R.vis_level + (e.r.cover != -1 ? R.cover_level : 0);
            unsigned averse = 0, before = all, out = all;                   // segments that count for nothing, and with them those that do not pass
            bool asks = false;
            if (loose) averse = averted(P, R, e);
            else term = closed(P, R, e);
            if (loose ? averse != all : term > 1e-12_r || can) {            // (else no light passes)
                out = before = blocked(P, R, B, e, averse);
                if (!round && at < l.tally[AGAIN] && l.state[it.leaf] == GIVEN) out |= unsigned(l.seen[it.leaf]) >> 16;        // confirm has traced what there was to trace
                else asks = out != all && beside(P, B, G, e);
            }
            if (!round && l.seen) l.seen[it.leaf] = before | out << 16;
            word = out | unsigned(S - __popc(averse)) << 25 | (asks ? ASKS : 0);
        }
    }
    l.mask[lane] = word, l.term[lane] = term;
    if (word & ASKS) l.asks[atomicAdd(l.tally + ASKERS, 1)] = lane;
}

// trace: the rays of the pairs that ask. listed: the lanes are those pairs and no others (Links.asks); else a lane a pair of the launch. A lane without a ray
// between lanes that trace saves nothing: the lanes beside it are no sooner done
KERNEL trace(unsigned n, Patches P, Rules R, Shapes B, Links l, int round, int first, int listed) {
    LANE(n);
    const int at = listed ? l.asks[lane] : int(lane);
    if (first + at >= pairs(l, round)) return;
    const unsigned word = l.mask[at], all = (1u << R.side * R.side) - 1;
    if (!(word & ASKS)) return;
    const Item it = item(l, round, first + at);
    int rays = 0;
    const unsigned out = hidden(P, R, B, patch(it.a), place(it.a), patch(it.b), place(it.b), word & all, rays);
    l.mask[at] = (word & ~all) | out;
    count(l, ROUNDS + EACH * round + TRACED, rays), count(l, ROUNDS + EACH * round + STOPPED, __popc(out) - __popc(word & all));
}

// settle: the pair's entries, or its children for the next round
KERNEL settle(unsigned n, Patches P, Rules R, Links l, int round, int first) {
    LANE(n);
    const int at = first + lane, S = R.side * R.side;
    if (at >= pairs(l, round)) return;
    const Item it = item(l, round, at);
    if (it.leaf >= l.leaf_room) return;
    const unsigned word = l.mask[lane], out = word & ((1u << S) - 1);
    const int rp = patch(it.a), sp = patch(it.b), open = S - __popc(out);
    const Place at_r = place(it.a), at_s = place(it.b);
    const Pair e = pair(P, rp, at_r, sp, at_s);
    Choice c = choice(P, R, e.r, e.s, e.er, e.es, at_r, at_s, limit(R, e.r, e.s));
    if (!round) c.leaf = true, c.split_r = c.split_s = false;
    bool wrote = false;
    if (c.leaf) {
        const bool can_s = at_s.l < R.vis_level, can_r = at_r.l < R.vis_level + (e.r.cover != -1 ? R.cover_level : 0);
        if (open && open < int(word >> 25 & 31) && (can_s || can_r)) {      // seen in part
            c.split_s = can_s && (c.size_s >= c.size_r || !can_r);
            c.split_r = !c.split_s;
        } else if (open) {
            write(P, R, l, e, l.term[lane] * open / S, out, it.leaf);
            wrote = true;
        }
    }
    const bool split = c.split_r || c.split_s;
    if (!round) {
        l.codes[2 * size_t(it.leaf)] = it.a, l.codes[2 * size_t(it.leaf) + 1] = it.b | (split ? SPLIT : 0);
        if (l.seen) l.seen[it.leaf] = (l.seen[it.leaf] & 0xffff) | out << 16;
    }
    if (l.census) {
        const int base = ROUNDS + EACH * round;
        count(l, base + PAIRS, 1), count(l, base + ASKING, word & ASKS ? 1 : 0), count(l, base + WROTE, wrote), count(l, base + CUT, split);
    }
    if (!split) return;
    const int to_at = atomicAdd(l.tally + QUEUE + round + 1, 4);
    if (to_at + 4 > l.queue_room) return;                                   // (the host sees that it is too little)
    int *to = (round & 1 ? l.even : l.odd) + 3 * size_t(to_at);
    for (int q = 0; q < 4; ++q, to += 3) {
        to[0] = c.split_r ? pack(rp, child(at_r, q)) : it.a;
        to[1] = c.split_r ? it.b : pack(sp, child(at_s, q));
        to[2] = it.leaf;
    }
}

// The box around all points of a patch at the present poses, [NP, 6] (least, largest): its corners, of a curved patch the points of its tables. All segments
// of its links start and end at such points or between them. Taken larger by ``more``
FN vec lower(vec a, vec b) { return {least(a.x, b.x), least(a.y, b.y), least(a.z, b.z)}; }
FN vec upper(vec a, vec b) { return {most(a.x, b.x), most(a.y, b.y), most(a.z, b.z)}; }
KERNEL hold(unsigned n, Patches P, real more, real *boxes) {
    LANE(n);
    vec low, high;
    if (P.row[lane] < 0) {
        const real *x = P.plane + lane * 15;
        const vec o = at(x), u = o + at(x + 3), v = o + at(x + 6), far = u + at(x + 6);
        low = lower(lower(o, u), lower(v, far)), high = upper(upper(o, u), upper(v, far));
    } else {
        const real *x = P.bent + size_t(P.row[lane]) * P.points * 9;
        low = high = at(x);
        for (int k = 1; k < P.points; ++k) low = lower(low, at(x + 9 * k)), high = upper(high, at(x + 9 * k));
    }
    real *to = boxes + 6 * size_t(lane);
    to[0] = low.x - more, to[1] = low.y - more, to[2] = low.z - more, to[3] = high.x + more, to[4] = high.y + more, to[5] = high.z + more;
}

// What an edit asks of the leaves. Two surfaces that have not moved, or that have moved as one body, keep their places to each other, and their leaves;
// between others the leaves are dropped (DROP). Of those that stay, the leaves with a patch whose covered part has changed are evaluated again (ANEW). The
// others keep their entries unless a shape of another body comes into the way of their segments or leaves it. Most leaves are far from everything that moved:
// one between surfaces that stand is kept (KEEP) when the hull of the boxes of its two patches (``boxes``) meets none of the boxes that hold a moved shape as it
// stood and as it stands. What is left is listed (OPEN) and decided by ``confirm``, lane beside lane: a lane that did that work here held up the lanes beside it.
// stamp: null, or of a patch the exposure's version since which its cover is what it is; seen: the version at the last update
KERNEL find(unsigned n, Patches P, Links l, Moves e, Movers m, const real *boxes, const int *stamp, int seen) {
    LANE(n);
    int *code = l.codes + 2 * size_t(lane), state = KEEP;
    const unsigned a = code[0], b = code[1];
    if (code[0] == -1) state = EMPTY;
    else {
        const int rp = patch(a), sp = patch(b), body = e.body[P.surface[rp]];
        if (body != e.body[P.surface[sp]]) state = DROP;
        else if (stamp && ((rp < P.covers && stamp[rp] > seen) || (sp < P.covers && stamp[sp] > seen))) state = ANEW;
        else if (body) state = OPEN;                                        // (all that stands has moved against this body)
        else if (m.count) {
            const Sweep s = sweep(boxes + 6 * size_t(rp), boxes + 6 * size_t(sp));
            for (int k = 0; k < m.count && state == KEEP; ++k)
                if (meets(s, m.reach + 6 * k)) state = OPEN;
        }
    }
    l.state[lane] = state;
    if (state == ANEW) l.todo[atomicAdd(l.tally + AGAIN, 1)] = lane;
    if (state == DROP) atomicAdd(l.tally + GONE, 1), code[0] = code[1] = -1;
    if (state == DROP || state == EMPTY) l.free[atomicAdd(l.tally + FREE, 1)] = lane;
    if (state == OPEN) l.maybe[atomicAdd(l.tally + MAYBE, 1)] = lane;
}

// The leaves that ``find`` left open (the lanes take those from ``first`` on). One is evaluated again (ANEW) if a shape of another body can meet its bundle and
// the leaf was split for its visibility, or if a shape of closed form of another body meets other segments than before the edit. A mesh of another body: the
// leaf is evaluated again if one of its segments meets the mesh's box before or after the edit; but a leaf between surfaces that stand, of which it is known
// what its segments met when they were last traced (Links.seen), stays open, and ``confirm`` asks the meshes themselves (with Rules.within a leaf within a
// body that moved as well). It is not known of a leaf whose body stands now and has moved since (CARRIED: a leaf within a moved body is kept with that mark).
// Without a ray: sift decides what needs none, so that the kernel with the rays holds nothing but them. The meshes are asked first,
// those with the largest boxes first: in a room whose walls are a mesh their box holds every leaf within a body that moved, and the first look decides it
KERNEL sift(unsigned n, Patches P, Rules R, Shapes B, Meshes G, Links l, Moves e, Movers M, int first) {
    LANE(n);
    if (int(first + lane) >= l.tally[MAYBE]) return;
    const int leaf = l.maybe[first + lane];
    const unsigned a = l.codes[2 * size_t(leaf)], b = l.codes[2 * size_t(leaf) + 1];
    const int rp = patch(a), sp = patch(b), body = e.body[P.surface[rp]];
    const bool kept = l.seen && !(b & SPLIT) && B.meshes && (body || !(a & CARRIED));      // what its segments met is known
    if (kept && !body && !M.forms) return;                                  // (nothing but meshes has moved against what stands: no shape of closed form is to ask)
    const Pair pq = pair(P, rp, place(a), sp, place(b));
    const Bound x = bound(P, pq.r, pq.er, pq.at_r), y = bound(P, pq.s, pq.es, pq.at_s);
    const real wide = most(reach(pq.er, x), reach(pq.es, y));              // all segments lie within this of the one between the centres
    const bool later = kept && (!body || R.within);                         // ``confirm`` asks the meshes
    int state = KEEP;
    bool maybe = false, made = false;
    if (!(b & SPLIT)) {
        Segments traced;
        for (int j = 0; j < G.count && !state && !(later && maybe); ++j) {
            const int k = G.large[j];
            if (e.by[k] == body) continue;
            for (int now = 1; now >= 0 && !state; --now) {
                const real *m = now ? B.into + 12 * k : e.before + 12 * (body * B.count + k);
                if (apart(m, MESH, x, y) || !passing(m, pq.er.x, pq.es.x, wide)) continue;
                maybe = true;
                if (later) break;
                if (!made) segments(P, R, pq, traced), made = true;
                if (crossing(R, m, traced)) state = ANEW;
            }
        }
        count(l, BY_BOX, state == ANEW);
    }
    for (int k = 0; k < B.count && !state; ++k) {
        const int kind = B.kind[k];
        if (e.by[k] == body || (kind == MESH && !(b & SPLIT))) continue;
        unsigned met[2] = {0, 0};
        for (int now = 0; now < 2 && !state; ++now) {
            const real *m = now ? B.into + 12 * k : e.before + 12 * (body * B.count + k);
            if (apart(m, kind, x, y)) continue;
            if (b & SPLIT) state = ANEW;
            else met[now] = stopped(P, R, kind, m, pq);
        }
        if (met[0] != met[1]) state = ANEW;
    }
    if (!state && maybe && later) return;
    count(l, OTHER, state == ANEW);
    l.state[leaf] = state;
    if (state) l.todo[atomicAdd(l.tally + AGAIN, 1)] = leaf;
    else if (body) l.codes[2 * size_t(leaf)] = a | CARRIED;
}

// The leaves that are still open: their segments are asked, one by one. A leaf between surfaces that stand asks the meshes that moved (``renewed``); one within
// a body that moved (Rules.within), against which all others have moved, asks all meshes. It is evaluated again only if a segment passes that did not, or the
// other way round, and then with what was found here (GIVEN), without another ray
KERNEL confirm(unsigned n, Patches P, Rules R, Shapes B, Links l, Moves e, Movers M, int first) {
    LANE(n);
    if (int(first + lane) >= l.tally[MAYBE]) return;
    const int leaf = l.maybe[first + lane];
    if (l.state[leaf] != OPEN) return;
    const unsigned a = l.codes[2 * size_t(leaf)], b = l.codes[2 * size_t(leaf) + 1];
    const int rp = patch(a), sp = patch(b);
    const Place at_r = place(a), at_s = place(b);
    const unsigned all = (1u << R.side * R.side) - 1, old = l.seen[leaf], before = old & all, was = old >> 16, asked = ~before & all;
    unsigned out;
    if (e.body[P.surface[rp]] || !M.now) {
        int rays = 0;
        out = hidden(P, R, B, rp, at_r, sp, at_s, before, rays);
        count(l, WITHIN, 1), count(l, AFRESH, rays);
    } else {
        const unsigned early = probes(R, asked);
        int traced[3] = {0, 0, 0};
        if (early) {                                                        // (the rule of ``hidden``: what the first ones say now)
            const unsigned met = renewed(P, R, B, M, rp, at_r, sp, at_s, early, was, traced);
            out = !met ? before : met == early ? all : before | met | stopped_by(P, R, B.meshes, rp, at_r, sp, at_s, asked & ~early);
            if (met && met != early) traced[2] += __popc(asked & ~early);
        } else out = before | renewed(P, R, B, M, rp, at_r, sp, at_s, asked, was, traced);
        count(l, LOOKED, 1), count(l, AS_NOW, traced[0]), count(l, AS_BEFORE, traced[1]), count(l, ALL_MESHES, traced[2]);
    }
    const int state = out != was ? GIVEN : KEEP;
    l.state[leaf] = state;
    if (!state) {
        if (e.body[P.surface[rp]]) l.codes[2 * size_t(leaf)] = a | CARRIED;
        return;
    }
    l.seen[leaf] = before | out << 16;
    l.todo[atomicAdd(l.tally + AGAIN, 1)] = leaf;
}

// the places of the entries that go
KERNEL lose(unsigned n, Links l) {
    LANE(n);
    if (l.state[l.data[size_t(lane) * WIDTH + 4]]) l.lost[atomicAdd(l.tally + LOST, 1)] = lane;
}

// With fewer new entries than dropped ones n places stay empty: those before the new end take the entries behind it. holes: the places before the
// end (low), and a mark on the others; rest: the entries behind it (high); fill: moves them
KERNEL holes(unsigned n, Links l, int end, int *low, bool *mark) {
    LANE(n);
    const int k = l.lost[l.tally[NEW] + lane];
    if (k < end) low[atomicAdd(l.tally + LOW, 1)] = k;
    else mark[k - end] = true;
}
KERNEL rest(unsigned n, Links l, int end, int *high, const bool *mark) {
    LANE(n);
    if (!mark[lane]) high[atomicAdd(l.tally + HIGH, 1)] = end + lane;
}
KERNEL fill(unsigned n, Links l, const int *low, const int *high) {
    LANE(n);
    if (lane >= l.tally[LOW]) return;
    const int *from = l.data + size_t(high[lane]) * WIDTH;
    int *to = l.data + size_t(low[lane]) * WIDTH;
    for (int k = 0; k < WIDTH; ++k) to[k] = from[k];
    if (l.fans) for (int k = 0; k < 4; ++k) l.fans[4 * size_t(low[lane]) + k] = l.fans[4 * size_t(high[lane]) + k];
}

// what every entry adds to the share of its receiver's directions, in projected solid angle, that its sender's patch fills: F [P, P] (receiver, sender)
KERNEL factors(unsigned n, const int *data, int NB, int P, const float *projected, float *F) {
    LANE(n);
    const int *entry = data + size_t(lane) * WIDTH, r = entry[0] / NB;
    atomicAdd(F + size_t(r) * P + entry[1] / NB, projected[entry[0] - r * NB] * *(const float *)(entry + 5) / 3.14159265358979f);
}

// the patches' data at new poses (rest frame to world, [surfaces, 4, 4]): of all patches the corner, edges and frame; of curved ones (``which``: their
// rows) the points. In double precision up to the last step, so that an update meets the numbers of a build from nothing
KERNEL planes(unsigned n, const double *pose, const int *surface, const double *from, real *to) {
    LANE(n);
    const double *m = pose + 16 * surface[lane], *x = from + 15 * lane;
    for (int k = 0; k < 15; k += 3)
        for (int a = 0; a < 3; ++a) to[15 * lane + k + a] = real(m[4 * a] * x[k] + m[4 * a + 1] * x[k + 1] + m[4 * a + 2] * x[k + 2] + (k ? 0. : m[4 * a + 3]));
}
KERNEL points(unsigned n, const double *pose, const int *surface, const int *which, int count, const real *from, real *to) {
    LANE(n);
    const int row = which[lane / count];
    const double *m = pose + 16 * surface[row];
    const size_t k = (size_t(row) * count + lane % count) * 9;
    for (int a = 0; a < 9; ++a) {
        const int c = a % 3, v = a - c;
        const double *w = m + 4 * c;
        to[k + a] = real(w[0]) * from[k + v] + real(w[1]) * from[k + v + 1] + real(w[2]) * from[k + v + 2] + (v ? 0_r : real(w[3]));
    }
}
