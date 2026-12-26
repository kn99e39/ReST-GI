// What the rays of the links cost by themselves, and what the work beside them costs in a kernel with rays (links_probe.py). A measurement, not part of the package.
#include "../../coflo/transport/links_kernels.cu"

// The rays of the leaves of a list, ``per`` leaves a lane. mode 0: all segments; 1: those that a round traces, with the work of ``ask`` in the same kernel (the leaf's term and
// the blockers of closed form first), as the rounds were one kernel once.
// idle: lanes whose number has one of these bits do nothing. told: rays, of them stopped
KERNEL shoot(unsigned n, Patches P, Rules R, Shapes B, Meshes G, const int *codes, const int *list, int per, int idle, int mode, int *told) {
    LANE(n);
    if (lane & idle) return;
    const int S = R.side * R.side;
    int rays = 0, hits = 0, traced = 0;
    for (int q = 0; q < per; ++q) {
        const int leaf = list[size_t(lane) * per + q];
        const unsigned a = codes[2 * size_t(leaf)], b = codes[2 * size_t(leaf) + 1] & ~SPLIT;
        const int rp = patch(a), sp = patch(b);
        unsigned known = 0;
        bool ask = true;
        if (mode) {
            const Pair e = pair(P, rp, place(a), sp, place(b));
            const bool loose = e.r.loose || e.s.loose;
            unsigned averse = 0;
            real term = 0;
            if (loose) averse = averted(P, R, e);
            else term = closed(P, R, e);
            known = (1u << S) - 1;
            if (loose ? averse != known : term > 1e-12_r) known = blocked(P, R, B, e, averse), ask = beside(P, B, G, e);
        }
        const unsigned out = ask ? hidden(P, R, B, rp, place(a), sp, place(b), known, traced) : known;
        rays += ask ? S - __popc(known) : 0, hits += __popc(out) - __popc(known);
    }
    if (rays) atomicAdd(told, rays);
    if (hits) atomicAdd(told + 1, hits);
}

// one ray a lane: segment lane % S of leaf lane / S
KERNEL shoot_one(unsigned n, Patches P, Rules R, Shapes B, const int *codes, const int *list, int *told) {
    LANE(n);
    const int S = R.side * R.side, leaf = list[lane / S];
    const unsigned a = codes[2 * size_t(leaf)], b = codes[2 * size_t(leaf) + 1] & ~SPLIT;
    const Segment g = segment(lane % S, R.side);
    const vec x = spot(P, side(P, patch(a)), place(a), g.fu, g.fv).x, way = spot(P, side(P, patch(b)), place(b), g.gu, g.gv).x - x;
    const real rest = 1e-4_r / most(norm(way), 1e-30_r);
    if (rest < .5_r && !passes(B.meshes, x, way, rest, 1 - rest)) atomicAdd(told + 1, 1);
}

// the same rays as numbers: where they start and their ways (rays), then nothing but the rays (shoot_given)
KERNEL rays(unsigned n, Patches P, Rules R, const int *codes, const int *list, real *from, real *way) {
    LANE(n);
    const int S = R.side * R.side, leaf = list[lane / S];
    const unsigned a = codes[2 * size_t(leaf)], b = codes[2 * size_t(leaf) + 1] & ~SPLIT;
    const Segment g = segment(lane % S, R.side);
    const vec x = spot(P, side(P, patch(a)), place(a), g.fu, g.fv).x, w = spot(P, side(P, patch(b)), place(b), g.gu, g.gv).x - x;
    from[3 * size_t(lane)] = x.x, from[3 * size_t(lane) + 1] = x.y, from[3 * size_t(lane) + 2] = x.z;
    way[3 * size_t(lane)] = w.x, way[3 * size_t(lane) + 1] = w.y, way[3 * size_t(lane) + 2] = w.z;
}
KERNEL shoot_given(unsigned n, Shapes B, const real *from, const real *way, int *told) {
    LANE(n);
    const vec x = at(from + 3 * size_t(lane)), w = at(way + 3 * size_t(lane));
    const real rest = 1e-4_r / most(norm(w), 1e-30_r);
    if (rest < .5_r && !passes(B.meshes, x, w, rest, 1 - rest)) atomicAdd(told + 1, 1);
}
