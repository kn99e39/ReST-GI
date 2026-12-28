// The Global state from factors that are kept (kept_factors.py).
#include "../physical/kernel.cuh"

// Which bins of every patch hold light of the source state: bits [P, words], word by word 32 bins; moments [P, NB, 5, 3]
KERNEL lit_bins(unsigned n, const float *moments, int NB, unsigned *bits) {
    LANE(n);
    const int words = (NB + 31) / 32, first = lane % words * 32;
    const float *m = moments + (size_t(lane / words) * NB + first) * 15;
    unsigned lit = 0;
    for (int b = 0; b < 32 && first + b < NB; ++b, m += 15) {
        float sum = 0;
        for (int k = 0; k < 15; ++k) sum += fabsf(m[k]);
        if (sum > 0) lit |= 1u << b;
    }
    bits[lane] = lit;
}

// The light of the source state in the latent of every patch: u [P, 3, K] = the sum over the bins of c [P, NB, 3, K, 5] x moments [P, NB, 5, 3]. Bins without light are not looked at: of a source state most have
// none, and what the lanes of a patch ask of one with light lies together
KERNEL taken_in(unsigned n, const float *factors, const float *moments, const unsigned *bits, int K, int NB, float *u) {
    LANE(n);
    const int words = (NB + 31) / 32, p = lane / (3 * K), c = lane / K % 3;
    const float *f = factors + (size_t(p) * NB * 3 * K + lane % (3 * K)) * 5, *m = moments + size_t(p) * NB * 15 + c;
    float sum = 0;
    for (int w = 0; w < words; ++w)
        for (unsigned left = bits[size_t(p) * words + w]; left; left &= left - 1) {
            const int b = w * 32 + __ffs(int(left)) - 1;
            const float *x = f + 15 * K * b, *y = m + 15 * b;
            sum += x[0] * y[0] + x[1] * y[3] + x[2] * y[6] + x[3] * y[9] + x[4] * y[12];
        }
    u[lane] = sum;
}
