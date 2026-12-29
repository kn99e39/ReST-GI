// What the Reconstructor (reconstructor.py) is told of an image of few samples, and the filter that its network draws.
#include "../physical/kernel.cuh"
#include "../physical/half.cuh"

constexpr int TOLD = 24, SIDE = 5, TAPS = SIDE * SIDE, INNER = 32, PASSES = 3;      // numbers that the network is told of a pixel; taps of a pass; numbers that it gives a pixel
constexpr int TAUGHT = 4;                   // samples a pixel up to which the networks are trained: an image of more is told as one of so many
FN int mirrored(int i, int n) { return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; }

struct Shots {                              // the first hits of the camera's rays (kernel_camera.cu)
    const int *key;                         // [pixels, spp]: the shape, -1: none
    const unsigned short *shade;            // [pixels, spp, 8], half precision: normal, distance from the eye, albedo, -
    int spp, width, height;
};
// The shapes that the samples of a pixel lie on, and the share of the pairs of a sample of one pixel and one of another that lie on the same. SPP 0: any number of samples, read when they are asked for; of more than
// TAUGHT the first ones alone speak for a pixel, as in the images that the networks know (the pairs of all would go with the square of their number: 35 ms for 32 samples of 512 x 512 pixels)
template <int SPP> struct Seen {
    int k[SPP];
    FN Seen(const Shots &s, int p) {
        if constexpr (SPP == 4) { const int4 v = ((const int4 *)s.key)[p]; k[0] = v.x, k[1] = v.y, k[2] = v.z, k[3] = v.w; }
        else if constexpr (SPP == 2) { const int2 v = ((const int2 *)s.key)[p]; k[0] = v.x, k[1] = v.y; }
        else k[0] = s.key[p];
    }
    FN int operator[](int i) const { return k[i]; }
};
template <> struct Seen<0> {
    const int *k;
    FN Seen(const Shots &s, int p) : k(s.key + size_t(p) * s.spp) {}
    FN int operator[](int i) const { return k[i]; }
};
template <int SPP> FN float same(const Seen<SPP> &a, const Seen<SPP> &b, int spp) {
    int sum = 0;
    if constexpr (SPP > 0) {
        #pragma unroll
        for (int i = 0; i < SPP; ++i)
            #pragma unroll
            for (int j = 0; j < SPP; ++j) sum += a[i] >= 0 && a[i] == b[j];
    } else for (int i = 0; i < spp; ++i) {
        const int k = a[i];
        if (k >= 0) for (int j = 0; j < spp; ++j) sum += b[j] == k;
    }
    return float(sum) / (spp * spp);
}
// How a pixel hangs together with itself, its neighbours, and the rings 2, 4 and 8 pixels around it: out[8]
template <int SPP> FN void hangs(const Shots &s, int p, int y, int x, float *out) {
    const Seen<SPP> own(s, p);
    const int many = least(s.spp, TAUGHT);
    const auto with = [&](int dy, int dx) { return same(own, Seen<SPP>(s, mirrored(y + dy, s.height) * s.width + mirrored(x + dx, s.width)), many); };
    out[0] = same(own, own, many), out[1] = with(0, 1), out[2] = with(1, 0), out[3] = with(1, 1), out[4] = with(1, -1);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int d = 2 << r;
        out[5 + r] = (with(-d, -d) + with(-d, 0) + with(-d, d) + with(0, -d) + with(0, d) + with(d, -d) + with(d, 0) + with(d, d)) / 8;
    }
}

// told [height / fold, width / fold, fold^2 TOLD] (half precision): of every pixel the logarithms of the camera's own light and of the state's, how it hangs together with the pixels around, the means of normal,
// distance and albedo and the spread of the albedo's brightness. light [pixels, 8] (half precision, which ends at 65504): the two lights, for the filter. emit, direct, state [pixels, 3]: the parts of the image
KERNEL tell(unsigned n, Shots s, const double *emit, const double *direct, const double *state, int fold, unsigned short *told, unsigned short *light) {
    LANE(n);
    const int p = lane, y = p / s.width, x = p % s.width;
    float out[TOLD], l[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < 3; ++c) {
        l[c] = float(emit[3 * size_t(p) + c] + direct[3 * size_t(p) + c]), l[3 + c] = float(state[3 * size_t(p) + c]);
        out[c] = log1pf(most(l[c], 0.f)), out[3 + c] = log1pf(most(l[3 + c], 0.f));
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) l[c] = least(l[c], 65504.f);
    ((uint4 *)light)[p] = eight(l);
    float mean[8] = {0, 0, 0, 0, 0, 0, 0, 0}, hit = 0;
    for (int k = 0; k < s.spp; ++k) {
        float a[8];
        eight(((const uint4 *)s.shade)[size_t(p) * s.spp + k], a);
        if (s.key[size_t(p) * s.spp + k] < 0) continue;
        const float bright = .2126f * a[4] + .7152f * a[5] + .0722f * a[6];
        for (int c = 0; c < 7; ++c) mean[c] += a[c];
        mean[7] += bright * bright, hit += 1;
    }
    out[6] = hit / s.spp;
    if (s.spp == 1) hangs<1>(s, p, y, x, out + 7);
    else if (s.spp == 2) hangs<2>(s, p, y, x, out + 7);
    else if (s.spp == 4) hangs<4>(s, p, y, x, out + 7);
    else hangs<0>(s, p, y, x, out + 7);
    const float per = 1 / most(hit, 1.f);
    for (int c = 0; c < 7; ++c) mean[c] *= per;
    const float bright = .2126f * mean[4] + .7152f * mean[5] + .0722f * mean[6];
    for (int c = 0; c < 3; ++c) out[15 + c] = mean[c], out[20 + c] = mean[4 + c];
    out[18] = mean[3] / 5, out[19] = log2f(float(least(s.spp, TAUGHT))) / 11, out[23] = sqrtf(most(mean[7] * per - bright * bright, 0.f));
    uint4 *to = (uint4 *)told + ((size_t(y / fold) * (s.width / fold) + x / fold) * (fold * fold) + (y % fold * fold + x % fold)) * (TOLD / 8);
    #pragma unroll
    for (int k = 0; k < TOLD / 8; ++k) to[k] = eight(out + 8 * k);
}

// What goes into a layer of the network that looks at two levels: the numbers of the coarser one, [low_height, low_width, a], brought to the places of the finer one (linear between the middles of the places; as they are
// where both have the same size), and behind them those of the finer one, [height, width, b]. a and b: multiples of 8; half precision
KERNEL joined(unsigned n, int width, int height, int low_width, int low_height, int a, int b, const unsigned short *low, const unsigned short *own, unsigned short *out) {
    LANE(n);
    const int y = lane / width, x = lane % width;
    uint4 *to = (uint4 *)out + size_t(lane) * ((a + b) / 8);
    const uint4 *from = (const uint4 *)low, *mine = (const uint4 *)own + size_t(lane) * (b / 8);
    if (low_width == width && low_height == height) {
        for (int k = 0; k < a / 8; ++k) to[k] = from[size_t(lane) * (a / 8) + k];
    } else {
        const float u = most((x + .5f) * low_width / width - .5f, 0.f), v = most((y + .5f) * low_height / height - .5f, 0.f);
        const int x0 = least(int(u), low_width - 1), y0 = least(int(v), low_height - 1), x1 = least(x0 + 1, low_width - 1), y1 = least(y0 + 1, low_height - 1);
        const float s = u - x0, t = v - y0, w[4] = {(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t};
        const size_t at[4] = {size_t(y0) * low_width + x0, size_t(y0) * low_width + x1, size_t(y1) * low_width + x0, size_t(y1) * low_width + x1};
        for (int k = 0; k < a / 8; ++k) {
            float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0}, z[8];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                eight(from[at[c] * (a / 8) + k], z);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sum[j] += w[c] * z[j];
            }
            to[k] = eight(sum);
        }
    }
    for (int k = 0; k < b / 8; ++k) to[a / 8 + k] = mine[k];
}

#ifdef WEIGHT
// One pass of the filter: every pixel takes the mean of 5 x 5 pixels, ``step`` apart, by weights that sum to one, others for the two lights. The weights are the exponentials of a linear function of the network's last
// numbers (inner [height / fold, width / fold, fold^2 INNER], half precision). They are made here and nowhere written down: with 150 numbers a pixel that took most of the time. What makes them, WEIGHT and BIAS (to the
// base 2), are constants of the program: to read them, 1,600 numbers a pixel, took most of the rest.
__device__ constexpr float weight[PASSES][2 * TAPS][INNER] = WEIGHT, bias[PASSES][2 * TAPS] = BIAS;
FN float exp2_of(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

template <int PASS> FN void pass_of(int width, int height, int x, int y, const float *f, const uint4 *from, float *out) {
    constexpr int step = 1 << PASS;
    float w[2 * TAPS], top[2] = {-1e30f, -1e30f}, whole[2] = {0, 0};
    #pragma unroll
    for (int t = 0; t < 2 * TAPS; ++t) {
        float s = bias[PASS][t];
        #pragma unroll
        for (int k = 0; k < INNER; ++k) s = fmaf(weight[PASS][t][k], f[k], s);
        w[t] = s, top[t / TAPS] = most(top[t / TAPS], s);
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) out[c] = 0;
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) {
        float a[8];
        eight(from[size_t(mirrored(y + (t / SIDE - SIDE / 2) * step, height)) * width + mirrored(x + (t % SIDE - SIDE / 2) * step, width)], a);
        const float u = exp2_of(w[t] - top[0]), v = exp2_of(w[TAPS + t] - top[1]);
        whole[0] += u, whole[1] += v;
        #pragma unroll
        for (int c = 0; c < 6; ++c) out[c] += (c < 3 ? u : v) * a[c];
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) out[c] /= whole[c / 3];
}
// from, to [pixels, 8] (half precision): the two lights before and after the pass; after the last pass image [pixels, 3], their sum, in place of ``to``
KERNEL filtered(unsigned n, int width, int height, int pass, int fold, const unsigned short *inner, const unsigned short *from, unsigned short *to, double *image) {
    LANE(n);
    const int y = lane / width, x = lane % width;
    const uint4 *own = (const uint4 *)inner + ((size_t(y / fold) * (width / fold) + x / fold) * (fold * fold) + (y % fold * fold + x % fold)) * (INNER / 8);
    float f[INNER], out[8];
    #pragma unroll
    for (int k = 0; k < INNER / 8; ++k) eight(own[k], f + 8 * k);
    if (pass == 0) pass_of<0>(width, height, x, y, f, (const uint4 *)from, out);
    else if (pass == 1) pass_of<1>(width, height, x, y, f, (const uint4 *)from, out);
    else pass_of<2>(width, height, x, y, f, (const uint4 *)from, out);
    if (image) for (int c = 0; c < 3; ++c) image[3 * size_t(lane) + c] = double(out[c]) + out[3 + c];
    else ((uint4 *)to)[lane] = eight(out);
}
#endif
