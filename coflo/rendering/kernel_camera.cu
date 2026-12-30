// The camera's first-hit pass (coflo.rendering.kernel_camera): one lane follows one sample of a pixel from the lens to the point where the state is read, and
// keeps what the camera owns of the light on the way. The estimator is that of TransportCamera's first-hit pass (transport_camera.py, which says who
// owns which path); the scene is the one for kernels (scene_kernel.cuh), so no response here is a delta distribution (rough glass goes on like a narrow lobe, through it or back):
//
//   EMIT  the emitter that the camera's ray meets, or the environment where it meets nothing
//   L1    at every hit on the carrier the light that arrives straight from the emitters, by a direction drawn towards them; where the material has a glossy part
//         also by the direction drawn from the material, the two with the weights of the power heuristic; and at the read point the light that the delta chains
//         bring there (Glints: the maps of coflo.transport.delta_chains)
//   read  at the first hit on a surface that is not a chain surface: one record, with the carrier's address of the point (hit_address.cuh, and where that does not answer mesh_address.cuh)
//
// A chain surface (View.narrow: a lobe narrower than a direction bin) continues the path by a direction drawn from its material. On any other surface with a
// glossy part the path is read, and the drawn direction is followed to its next hit for the emitters alone.
//
// Whether anything is in the way of the light of the directions drawn towards the emitters is asked afterwards, by a kernel that does nothing else (``unhidden``): first_hit writes down what each
// of them brings if nothing is (Waiting). Asked on the spot these rays cost several times as much, since all that a path knows is put away for each and taken up again.
//
// With -DSKY=1 the light of the environment that arrives straight at the read point is taken in two parts (sky_light.cuh). The direction towards the emitters asks the sun (or an
// emitter that is no environment). The sky comes from the map of the patch (sky_map.cuh), for the diffuse part of the response; for its glossy part it is what the direction
// drawn from the material meets. On a chain surface nothing changes.
#include "../physical/half.cuh"
#include "../physical/scene_kernel.cuh"
#include "../geometry/hit_address.cuh"
#include "../transport/sky_map.cuh"
#ifndef SKY
#define SKY 0
#endif
#ifndef WAYS
#define WAYS 1                      // along how many directions a path goes on from the first narrow lobe that it meets
#endif

using namespace tracer;

struct View {
    const float *lens;              // [14]: the eye, the direction through the middle of the film (unit), the steps to its right and upper edge, the near and the far distance
    const int *narrow;              // [surfaces]: whether the path goes on there; null: nowhere
    const int *group;               // [surfaces, 2]: the material group of a surface, and whether the group's scale is the diffuse reflectance at the point; null: no materials in the records
    int width, height, offset;      // of the film; the pixel of the launch's first lane
    int first, per, spp, reads;     // a launch takes the samples first .. first + per - 1 of spp a pixel, one lane each, the lanes of a pixel side by side; the
                                    // samples below ``reads`` leave a record
    int depths;                     // hits at which a path may go on (DEPTHS - 1 at most count)
    int index;                      // the sample 0 of a pixel is this point of its low-discrepancy sequences, which are its own; or -1: the samples of all pixels are the points of one, those of a pixel behind each other and
                                    // the pixels along a curve that fills square after square. The samples of any such square are dealt out as evenly as those of a pixel, so that what is wrong in one is made up for by
                                    // its neighbours, and little of it is left where an image is filtered (Ahmed and Wonka 2020, Screen-space blue-noise diffusion of Monte Carlo sampling error via hierarchical ordering of pixels)
    unsigned seed, key;             // of the random numbers, and of the sequences' scrambling
    int suns;                       // SKY: directions towards the sun at a read point
    int middle;                     // whether the one sample of a pixel goes through its middle
    int through;                    // whether a path goes on through a medium, without a collision
    float share;                    // camera samples a record: spp / reads
    int apart;                      // whether the sums of the light (Sums.emit, direct) and the records are by samples, pixel x spp + sample, and not by pixels
    int points;                     // whether every record says which point of the scene it is: surface, prim, point and direction. Else those alone whose address is left to the carrier
};

struct Glints {                     // DeltaChains.tables: the light that delta chains bring to the patches
    const int *has, *offset, *cells, *n;        // [patches]: whether a patch has a map, the first node and the first cell of its grid, its cells along an axis
    const float *irradiance, *way;              // [nodes, 3]; [cells, picks, 3]: directions of arrival (world, away from the surface)
    int picks;
};

struct Sums {
    double *emit, *direct, *open;   // [pixels, 3] each: sums over the samples (View.apart: the first two [pixels x spp, 3]); every lane adds its own, atomically
    int *left;                      // [1]: set where a record's address was left to the carrier
};

struct Records {                    // one row a record, in the order in which the lanes get to them: a lane takes the next row from the counter
    int *count;                     // [1]: the rows that are taken; more than ``room``: that many were wanted
    int room;                       // rows
    int *surface, *prim, *pixel, *patch, *bin, *group;
    float *point, *direction, *weight, *scale, *q;
};

struct Shots {                      // what the rays of the image meet first, for who looks at the image afterwards (reconstructor.cu); null: nobody asks
    int *key;                       // [pixels, spp]: the shape, -1: none; seen through glass what stands behind it, as another thing (BEHIND more), for glass by itself says nothing of what the pixel shows
    unsigned short *shade;          // [pixels, spp, 8], half precision: its normal (towards the camera), the distance from the eye, the albedo of its diffuse part, 0
    float *place;                   // [pixels, spp, 2]: where in the pixel the ray goes through (null: nobody asks)
};

struct Waiting {                    // light on its way to a pixel, if nothing is in the way
    float *from, *along;            // [room, 4]: where its ray starts, and how far it goes; its direction, and the pixel (the bits of an int); -1 - pixel: light (below zero) that counts where the moving shapes alone are in the way
    float *light;                   // [room, 3]
    int *count;                     // [1]: how many there are; those beyond ``room`` are lost, and the caller asks once more with room for them
    int room;
};

enum { LEFT = -2 };                 // Records.patch of a record whose address the kernel could not give
enum { DEPTHS = 64 };               // bound of the loop of a lane: its hits
enum { BEHIND = 1 << 20 };          // Shots.key

struct Pair { float x, y; };

// ---------------------------------------------------------------------------------------------------- numbers
// Point ``index`` of a (0, 2)-sequence in base 2 (van der Corput and Sobol'), scrambled by a key: of the points k 2^m .. (k + 1) 2^m - 1 one lies in each of the 2^m strips and boxes. which: one sequence for each thing
// that is drawn. The sequences take their points in orders of their own (``shuffled``): else the place in the pixel would tell the point on the emitters, and the mean over the samples of one key would be that over a
// surface in the space of the numbers, however many they are.
FN unsigned reversed(unsigned x) {
    x = (x >> 16) | (x << 16);
    x = ((x & 0xff00ff00u) >> 8) | ((x & 0x00ff00ffu) << 8);
    x = ((x & 0xf0f0f0f0u) >> 4) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x & 0xccccccccu) >> 2) | ((x & 0x33333333u) << 2);
    return ((x & 0xaaaaaaaau) >> 1) | ((x & 0x55555555u) << 1);
}
// Owen's scrambling of the digits by a hash (Laine and Karras 2011, with the constants of Burley 2020), on numbers whose first digit is the lowest bit
FN unsigned owen(unsigned x, unsigned seed) {
    x += seed;
    x ^= x * 0x6c50b47cu, x ^= x * 0xb82f1e52u, x ^= x * 0xc7afe638u, x ^= x * 0x8d22f6e6u;
    return x;
}
// The place of a sample in another order of the samples, which keeps the samples of every block k 2^m .. (k + 1) 2^m - 1 together in one such block
FN unsigned shuffled(unsigned index, unsigned seed) { return reversed(owen(reversed(index), seed)); }
FN Pair point(unsigned index, unsigned key, unsigned which) {
    const unsigned a = mixed(key * 0x9e3779b9u + which);
    unsigned x = shuffled(index, mixed(a ^ 0x51ed27u));
    const unsigned first = reversed(owen(x, a));
    x ^= (x >> 16) & 0x0000ffffu, x ^= (x >> 8) & 0x00ff00ffu, x ^= (x >> 4) & 0x0f0f0f0fu, x ^= (x >> 2) & 0x33333333u, x ^= (x >> 1) & 0x55555555u;       // (Sobol's second matrix, Pascal's triangle modulo 2)
    const unsigned second = reversed(owen(x, mixed(a ^ 0x85ebca6bu)));
    return {(first >> 8) * 0x1p-24f, (second >> 8) * 0x1p-24f};
}
// The place of the pixel (x, y) on the curve that fills every square of 2^k x 2^k pixels one after the other
FN unsigned along_the_curve(unsigned x, unsigned y) {
    unsigned long long z = x | (unsigned long long)(y) << 32;
    z = (z | z << 8) & 0x00ff00ff00ff00ffull, z = (z | z << 4) & 0x0f0f0f0f0f0f0f0full, z = (z | z << 2) & 0x3333333333333333ull, z = (z | z << 1) & 0x5555555555555555ull;
    return unsigned(z) | unsigned(z >> 32) << 1;
}

// the power heuristic: the weight of a direction drawn with the density ``own`` that the other way draws with ``other``
FN real share(real own, real other) {
    const real ratio = other / most(own, real(1e-30));
    return 1 / (1 + ratio * ratio);
}

// sum += beta w L, where that is a number
FN void gain(float *sum, const float *beta, real w, const float *L) {
    const float r = float(beta[0] * w * L[0]), g = float(beta[1] * w * L[1]), b = float(beta[2] * w * L[2]);
    if (isfinite(r) && isfinite(g) && isfinite(b)) sum[0] += r, sum[1] += g, sum[2] += b;
}

// The light of the source that reaches the point x of a patch through delta chains and leaves along wi (of x's frame): the irradiance of the patch's map at
// (u, v), bilinear, with a direction of arrival drawn from those kept in its cell, times the response without the cosine (DeltaChains.look_up,
// TransportCamera._chain_light).
FN void glint(const Scene &scene, const Glints &G, const Surface &x, vec wi, long long patch, float u, float v, real pick, const float *beta, real weight, float *sum) {
    if (!G.has[patch]) return;
    const int n = G.n[patch], last = most(n, 1) - 1;
    const float a = u * n, b = v * n;
    const int i = between(int(a), 0, last), j = between(int(b), 0, last);
    const float fx = a - i, fy = b - j;
    const float *node = G.irradiance + 3 * (size_t(G.offset[patch]) + size_t(i) * (n + 1) + j), *next = node + 3 * size_t(n + 1);
    const size_t cell = (size_t(G.cells[patch]) + size_t(i) * n + j) * G.picks + between(int(pick * G.picks), 0, G.picks - 1);
    const vec arrival = to_local(x, unit(read3(G.way + 3 * cell)));
    if (!(arrival.z > real(1e-3))) return;
    float f[3], E[3];
    eval(scene, x.material, x.u, x.v, wi, arrival, f);
    for (int c = 0; c < 3; ++c) E[c] = ((1 - fx) * ((1 - fy) * node[c] + fy * node[3 + c]) + fx * ((1 - fy) * next[c] + fy * next[3 + c])) * f[c];
    gain(sum, beta, weight / arrival.z, E);                 // (the irradiance holds the arrival's cosine, and so does f)
}

// The light beta w L from the direction d and the distance ``distance`` at x, for the pixel (tracer::reaches, which ``unhidden`` asks)
FN void wait(const Waiting &W, const Surface &x, vec d, real distance, int pixel, const float *beta, real w, const float *L) {
    const float light[3] = {float(beta[0] * w * L[0]), float(beta[1] * w * L[1]), float(beta[2] * w * L[2])};
    if (!(isfinite(light[0]) && isfinite(light[1]) && isfinite(light[2]))) return;
    const int k = atomicAdd(W.count, 1);
    if (k >= W.room) return;
    const vec o = leave(x, d);
    real far = FAR;
    if (distance < FAR) {
        const vec way = x.p + distance * d - o;
        const real length = norm(way);
        d = (1 / length) * way, far = length * (1 - SHADOW);
    }
    ((float4 *)W.from)[k] = float4{float(o.x), float(o.y), float(o.z), float(far)}, ((float4 *)W.along)[k] = float4{float(d.x), float(d.y), float(d.z), __int_as_float(pixel)};
    for (int c = 0; c < 3; ++c) W.light[3 * size_t(k) + c] = light[c];
}

// The sky's light that arrives at the point x of a patch and leaves along wi by the diffuse part of the response: the irradiance of the patch's map at (u, v) times that part
// for its mean cosine of arrival. At a place for which the map does not speak (sky_map.cuh, holds) the sky is asked by ``rays`` directions, drawn by what the patch sees of it.
// What moving shapes take of the light that the map has (SkyMap.taken) is asked by one such direction: a patch can be large beside the shadow of what moves over it. index, key, which: of its numbers (point)
FN void from_map(const Scene &scene, const SkyLight &sky, const SkyMap &map, const Surface &x, vec wi, long long patch, float u, float v, int rays, unsigned index, unsigned key, unsigned which, const float *beta,
                 real weight, float *sum, const Waiting *waiting, int pixel) {
    const real mu = map.cosine[patch];
    float f[3], E[3];
    if (!holds(map, patch, u, v)) {
        for (int k = 0; k < rays && k < 4096; ++k) {
            vec d;
            const Pair r = point(index * unsigned(rays) + unsigned(k), key, which + 4);
            const real pdf = from_sky(scene, sky, map.view + size_t(patch) * map.fields, r.x, r.y, d, E), c = pdf > 0 ? to_local(x, d).z : 0_r;
            if (!(c > real(1e-7)) || !(E[0] + E[1] + E[2] > 0) || !reaches(scene, x, d, FAR)) continue;
            matte(scene, x.material, x.u, x.v, wi, c, f);
            for (int a = 0; a < 3; ++a) E[a] *= f[a];
            gain(sum, beta, weight / (pdf * rays), E);
        }
        return;
    }
    matte(scene, x.material, x.u, x.v, wi, mu, f);
    sky_on(map, patch, u, v, E);
    for (int c = 0; c < 3; ++c) E[c] *= f[c];
    gain(sum, beta, weight / mu, E);
    if (!map.taken || map.taken[patch] != 1) return;
    vec d;
    const Pair r = point(index, key, which + 5);
    const real pdf = from_sky(scene, sky, map.view + size_t(patch) * map.fields, r.x, r.y, d, E), c = pdf > 0 ? to_local(x, d).z : 0_r;
    if (!(c > real(1e-7)) || !(E[0] + E[1] + E[2] > 0)) return;
    matte(scene, x.material, x.u, x.v, wi, c, f);
    for (int a = 0; a < 3; ++a) E[a] *= f[a];
    if (waiting) wait(*waiting, x, d, FAR, -1 - pixel, beta, -weight / pdf, E);
    else if (!reaches(scene, x, d, FAR, MOVING) && reaches(scene, x, d, FAR, STANDING)) gain(sum, beta, -weight / pdf, E);
}

// Straight on through the body of a medium that begins at x: beta times what of the light is not taken on the way, o: the point behind it. false: the way does not end at the medium's own boundary. Where less than a
// twentieth is left some go on for all, by the number pick
FN bool crossed(const Scene &scene, const Surface &x, vec way, real pick, float *beta, vec &o) {
    const float *matter = scene.matter + size_t(x.material) * F_COLUMNS;
    const real step = matter[F_ALPHA];
    const Hit there = nearest(scene.world, x.p + step * way, way, 0, FAR);
    if (there.prim < 0) return false;
    const Surface y = surface(scene, there);
    if (y.shape != x.shape) return false;
    float left[3];
    for (int c = 0; c < 3; ++c) left[c] = float(exp(-matter[F_N + c] * (there.t + step)));
    const float go = least(20 * most(most(left[0], left[1]), left[2]), 1.f);
    if (!(pick < go)) return false;
    for (int c = 0; c < 3; ++c) beta[c] *= left[c] / go;
    o = y.p + step * way;
    return true;
}

FN void put(float *to, vec a) { to[0] = float(a.x), to[1] = float(a.y), to[2] = float(a.z); }

// sum += x, by a lane among others that add to the same sum
FN void add(double *sum, const float *x) {
    for (int c = 0; c < 3; ++c)
        if (x[c] != 0) atomicAdd(sum + c, double(x[c]));
}

// ---------------------------------------------------------------------------------------------------- the pass
KERNEL first_hit(unsigned n, Scene scene, HitCharts hits, MeshCharts charts, View view, Glints glints, SkyLight sky, SkyMap map, Sums sums, Records records, Shots shots, Waiting waiting) {
    LANE(n);
    const unsigned pixel = unsigned(view.offset) + lane / unsigned(view.per);
    const int number = view.first + int(lane % unsigned(view.per));         // of the sample, among those of its pixel
    const vec eye = read3(view.lens), ahead = read3(view.lens + 3), right = read3(view.lens + 6), up = read3(view.lens + 9);
    const real near = view.lens[12], far = view.lens[13];
    float emit[3] = {0, 0, 0}, direct[3] = {0, 0, 0}, open = 0;
    const unsigned id = pixel * unsigned(view.spp) + unsigned(number);
    const bool recorded = number < view.reads;
    const unsigned at = view.apart ? id : pixel;            // where its light goes
    const bool whole = view.index < 0;
    const unsigned key = whole ? view.key : mixed(pixel ^ mixed(view.key)), start = whole ? along_the_curve(pixel % unsigned(view.width), pixel / unsigned(view.width)) * unsigned(view.spp) + unsigned(number) : unsigned(view.index + number);
    // the ray through a point of the pixel (a box filter), from the near distance on
    const Pair place = view.middle ? Pair{.5f, .5f} : point(start, key, 0);
    const real fx = (real(pixel % unsigned(view.width)) + place.x) / view.width, fy = (real(pixel / unsigned(view.width)) + place.y) / view.height;
    vec way = unit(ahead + (2 * fx - 1) * right + (1 - 2 * fy) * up);
    const real cosine = dot(way, ahead);
    vec o = eye + (near / cosine) * way;
    real reach = (far - near) / cosine;
    float beta[3] = {1, 1, 1};
    bool own = true, part = false, ending = false;      // own: no scattering yet, an emitter met is the camera's; part: the direction was drawn from a material and shares
    real part_pdf = 0;                                  // the emitters' light with the next-event estimate at its origin; ending: it is followed for that alone
    int part_own = 1, part_asks = 1;                    // how many directions of either kind there were (the share of a path that is one of several is in beta)
    vec part_from = eye;
    float coat[3] = {0, 0, 0};                          // SKY: of a direction drawn at the read point, beta for the glossy part of the response alone
    const int depths = least(view.depths, DEPTHS - 1);
    if (shots.key) shots.key[id] = -1;
    if (shots.place) shots.place[2 * size_t(id)] = place.x, shots.place[2 * size_t(id) + 1] = place.y;
    // Where the path meets glass before anything else has happened to it, it goes both ways: what comes back at once, what goes through after that path has ended. (A lamp that is mirrored in a dome of glass is a
    // hundred times as bright as what lies behind it: a coin that sends one path in twenty-five there made two thirds of the noise of the Spaceship.) So it does where the path that went through meets glass
    // again, the other side of the pane (that wall mirrors the lamp as the first one does). Later glass draws one way.
    // From the first narrow lobe that it meets (no glass) a path goes on along WAYS directions of that lobe, each with its share, and asks as many towards the emitters: what a lamp or a lit surface sends into a lobe of a polished thing is the
    // larger part of the noise there, and most pixels of an image show none. Every one of these paths is as one of so many more samples of the pixel from there on (``index``).
    struct Path { float beta[3]; vec way, o, from; real pdf; int depth, own, asks, walls; unsigned index; bool several; } line[WAYS + 1];
    int held = 0, first = 0, walls = 0;                 // paths in line; the first hit of this one; walls of glass that it went through as one of two
    unsigned index = start;                             // its number in the sequences
    bool several = false, told = !shots.key;            // whether it is one of several already
    for (;;) {
    bool mirrored = false;                              // it has left the straight way, on which another one goes on
    for (int depth = first; depth <= depths; ++depth) {
        const Hit hit = nearest(scene.world, o, way, 0, reach);
        gather_by(0, 0);                    // (what a ray met is put side by side: 6.5 -> 3.9 ms for the Spaceship's four samples; the material as a hint adds nothing to it)
        float L[3];
        reach = FAR;
        if (hit.prim < 0) {
            escaped(scene, way, L);
            if (own) gain(emit, beta, 1, L);
            if (part && SKY && ending) {
                if (above(sky, L)) gain(direct, beta, share(part_pdf, view.suns * sun_density(scene, sky, way, part_from)), L);
                else gain(direct, coat, 1, L);
            } else if (part) gain(direct, beta, share(part_own * part_pdf, part_asks * towards_density(scene, way, part_from)), L);
            break;
        }
        Surface x = surface(scene, hit);
        if (x.light >= 0) {
            emitted(scene, x, -1 * way, L);
            if (own) gain(emit, beta, 1, L);
            if (part) gain(direct, beta, share(part_own * part_pdf, SKY && ending ? view.suns * sun_density(scene, sky, x, part_from) : part_asks * towards_density(scene, x, part_from)), L);
        }
        if (ending) break;
        face(x, way);
        const vec back = -1 * way, wi = to_local(x, back);
        const bool open_both = clear(scene, x.material);                         // (glass: light and path are on either side)
        if (open_both) dimmed(scene, x.material, wi, hit.t, beta);
        if (!told && (walls ? !open_both && !mirrored : !depth)) {
            float s[8];
            shots.key[id] = walls ? x.shape + BEHIND : x.shape, told = walls || !open_both;
            put(s, x.n), s[3] = float(norm(x.p - eye)), s[7] = 0;
            diffuse_reflectance(scene, x.material, x.u, x.v, wi, s + 4);
            ((uint4 *)shots.shade)[id] = eight(s);
        }
        if (x.surface < 0 || x.light >= 0 || !((open_both ? fabs(wi.z) : wi.z) > real(1e-6))) break;
        const bool inner = body(scene, x.material), narrow = !inner && view.narrow && view.narrow[x.surface], coated = !narrow && depth < depths && glossy(scene, x.material), shared = narrow || coated;
        const unsigned which = 8 * unsigned(4 * depth + walls);                 // (sequences of this hit's own: the samples of a pixel are dealt out evenly at every hit, and not at the first one alone)
        // the light that comes straight from the emitters
        const bool apart = SKY && !narrow, part_ways = WAYS > 1 && narrow && !open_both && !several;
        const int asks = apart ? view.suns : part_ways ? WAYS : 1, ways = part_ways ? WAYS : 1;
        for (int k = 0, many = asks; k < many && !inner; ++k) {                             // (what a medium sends is in the state, from the light that it scattered once on)
            const Pair to_light = point(index * many + k, key, which + 1);
            const Lit lit = apart ? towards_sun(scene, sky, x.p, to_light.x, 0, to_light.y, true) : towards(scene, x.p, to_light.x, to_light.y);
            const vec to = to_local(x, lit.d);
            if (lit.pdf > 0 && (open_both ? fabs(to.z) : to.z) > real(1e-7)) {
                float f[3];
                const real other = eval_pdf(scene, x.material, x.u, x.v, wi, to, f);
                for (int c = 0; c < 3; ++c) f[c] *= lit.L[c];
                if (f[0] + f[1] + f[2] > 0) wait(waiting, x, lit.d, lit.distance, int(at), beta, (shared ? share(many * lit.pdf, ways * other) : 1_r) / (many * lit.pdf), f);
            }
        }
        // the read point: its record, and the light that the chains bring there
        const int row = !narrow && recorded ? atomicAdd(records.count, 1) : records.room;
        if (row < records.room) {
            atlas::Spot a;
            const size_t slot = size_t(row);
            bool known = atlas::met(hits, scene.pose + 12 * size_t(x.shape), hit.prim, float(hit.u), float(hit.v), back, a);
            if (!known) {
                atlas::Address slow;
                known = atlas::located(charts, x.surface, x.prim, atlas::D3{x.p.x, x.p.y, x.p.z}, atlas::D3{back.x, back.y, back.z}, slow);
                if (known) {
                    a.patch = int(slow.patch), a.bin = int(slow.bin);
                    for (int c = 0; c < 4; ++c) a.q[c] = float(slow.q[c]);
                }
            }
            records.pixel[slot] = int(at);
            if (view.points || !known) {
                records.surface[slot] = x.surface, records.prim[slot] = x.prim;
                put(records.point + 3 * slot, x.p), put(records.direction + 3 * slot, back);
            }
            for (int c = 0; c < 3; ++c) records.weight[3 * slot + c] = beta[c];
            if (records.group) {
                float scale[3] = {1, 1, 1};
                records.group[slot] = view.group[2 * size_t(x.surface)];
                if (view.group[2 * size_t(x.surface) + 1]) {
                    diffuse_reflectance(scene, x.material, x.u, x.v, wi, scale);
                    for (int c = 0; c < 3; ++c) scale[c] = most(scale[c], 1e-4f);
                }
                for (int c = 0; c < 3; ++c) records.scale[3 * slot + c] = scale[c];
            }
            records.patch[slot] = known ? a.patch : LEFT;
            if (known) {
                records.bin[slot] = a.bin;
                for (int c = 0; c < 4; ++c) records.q[4 * slot + c] = a.q[c];
                if (glints.has && !inner) glint(scene, glints, x, wi, a.patch, a.q[0], a.q[1], point(index, key, which + 3).y, beta, view.share, direct);
                if (SKY && !inner) from_map(scene, sky, map, x, wi, a.patch, a.q[0], a.q[1], view.suns, index, key, which, beta, view.share, direct, &waiting, int(at));
            } else
                sums.left[0] = 1;
        }
        // on through a medium without a collision, or by a direction drawn from the material
        if (inner) {
            if (!view.through) break;
            if (depth == depths) {
                open += 1;
                break;
            }
            if (!crossed(scene, x, way, point(index, key, which + 3).x, beta, o)) break;
            own = true, part = ending = false;              // (nobody else brings what an emitter behind it sends this way: to a ray towards it the medium is a wall)
            continue;
        }
        if (!shared) break;
        if (depth == depths) {
            open += 1;
            break;
        }
        const Pair onward = point(index * unsigned(ways), key, which + 2);
        const auto wait_in_line = [&](const Scattered &to, unsigned number, int through) {
            Path &a = line[held++];
            for (int c = 0; c < 3; ++c) a.beta[c] = beta[c] * to.weight[c];
            a.way = to_world(x, to.wo), a.o = leave(x, a.way), a.from = x.p, a.pdf = to.pdf, a.depth = depth, a.own = ways, a.asks = asks, a.walls = through, a.index = number, a.several = several || ways > 1;
        };
        const bool both = open_both && !several && (walls ? walls < 2 && depth == first : own);
        if (both) {
            const Scattered through = sample(scene, x.material, x.u, x.v, wi, 0, onward.x, onward.y, false, 2);
            mirrored = through.pdf > 0;
            if (mirrored) wait_in_line(through, index, walls + 1);
        }
        if (ways > 1) {
            for (int c = 0; c < 3; ++c) beta[c] /= ways;
            for (unsigned k = 1; k < unsigned(ways); ++k) {
                const Pair two = point(index * ways + k, key, which + 2);
                const Scattered to = sample(scene, x.material, x.u, x.v, wi, point(index * ways + k, key, which + 3).x, two.x, two.y, false, 0);
                if (to.pdf > 0 && to.wo.z > real(1e-7)) wait_in_line(to, index * ways + k, walls);
            }
        }
        index *= unsigned(ways);
        const Scattered drawn = sample(scene, x.material, x.u, x.v, wi, point(index, key, which + 3).x, onward.x, onward.y, false, both ? 1 : 0);
        several = several || ways > 1;
        if (!(drawn.pdf > 0) || !((open_both ? fabs(drawn.wo.z) : drawn.wo.z) > real(1e-7))) break;
        if (SKY && !narrow) {
            matte(scene, x.material, x.u, x.v, wi, drawn.wo.z, coat);
            for (int c = 0; c < 3; ++c) coat[c] = beta[c] * most(drawn.weight[c] - float(coat[c] / drawn.pdf), 0.f);
        }
        for (int c = 0; c < 3; ++c) beta[c] *= drawn.weight[c];
        if (!(isfinite(beta[0]) && isfinite(beta[1]) && isfinite(beta[2]))) break;
        way = to_world(x, drawn.wo), o = leave(x, way);
        part = true, part_pdf = drawn.pdf, part_from = x.p, part_own = ways, part_asks = asks, ending = coated, own = false;
    }
    if (!held) break;
    const Path &next = line[--held];
    first = next.depth + 1, way = next.way, o = next.o, reach = FAR, part = true, part_pdf = next.pdf, part_from = next.from, part_own = next.own, part_asks = next.asks, walls = next.walls, index = next.index, several = next.several, ending = own = false;
    for (int c = 0; c < 3; ++c) beta[c] = next.beta[c];
    }
    const float opened[3] = {open, open, open};
    add(sums.emit + 3 * size_t(at), emit), add(sums.direct + 3 * size_t(at), direct), add(sums.open + 3 * size_t(pixel), opened);
}

// The light that waits (Waiting) goes to its pixels where nothing is in its way
KERNEL unhidden(unsigned n, Scene scene, Waiting waiting, Sums sums) {
    LANE(n);
    if (int(lane) >= waiting.count[0] || int(lane) >= waiting.room) return;
    const float4 a = ((const float4 *)waiting.from)[lane], b = ((const float4 *)waiting.along)[lane];
    const vec o = {a.x, a.y, a.z}, d = {b.x, b.y, b.z};
    const int pixel = __float_as_int(b.w);
    const bool taken = pixel < 0, open = passes(scene.world, o, d, 0, a.w, taken ? unsigned(MOVING) : unsigned(ALL));
    if (taken ? !open && passes(scene.world, o, d, 0, a.w, STANDING) : open) add(sums.direct + 3 * size_t(taken ? -1 - pixel : pixel), waiting.light + 3 * size_t(lane));
}

// The chains' light, and that of the sky's maps, at read points whose address the carrier gave after the pass (rows of the records, which hold the addresses now): the ray from just above
// the point finds the surface again, as TransportCamera._chain_light_open does. Several rows can belong to one pixel.
KERNEL late_glints(unsigned n, Scene scene, View view, Glints glints, SkyLight sky, SkyMap map, Sums sums, Records records, const long long *rows) {
    LANE(n);
    const size_t row = size_t(rows[lane]);
    const vec back = read3(records.direction + 3 * row), way = -1 * back;
    const Hit hit = nearest(scene.world, read3(records.point + 3 * row) + real(1e-3) * back, way, 0, FAR);
    if (hit.prim < 0) return;
    Surface x = surface(scene, hit);
    face(x, way);
    const vec wi = to_local(x, back);
    if (x.surface != records.surface[row] || !(wi.z > real(1e-6))) return;
    float sum[3] = {0, 0, 0};
    if (glints.has) glint(scene, glints, x, wi, records.patch[row], records.q[4 * row], records.q[4 * row + 1], uniform(unsigned(row), 2, view.seed + 0x51ed27u), records.weight + 3 * row, view.share, sum);
    if (SKY) from_map(scene, sky, map, x, wi, records.patch[row], records.q[4 * row], records.q[4 * row + 1], view.suns, unsigned(row), view.seed + 0x51ed27u, 0, records.weight + 3 * row, view.share, sum, nullptr, 0);
    for (int c = 0; c < 3; ++c) atomicAdd(sums.direct + 3 * size_t(records.pixel[row]) + c, double(sum[c]));
}
