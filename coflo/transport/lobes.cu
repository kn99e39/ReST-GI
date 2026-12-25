// What a response tells apart of the light at a spatial node, and what it sends for it (lobes.py). A state holds these numbers for every
// spatial node, colours innermost: [patches, numbers, nodes, 3].
#include "../physical/kernel.cuh"

#ifndef NPHI
#define NPHI 16                             // azimuth sectors of the direction bins
#endif
constexpr int HALF = NPHI / 2;

// cos and sin of 2 pi k / NPHI. The loops that ask for them are unrolled, so the compiler puts the numbers in their places
FN constexpr float wave(int k, bool sine) {
    const int t = (k % NPHI + NPHI) % NPHI;
    const double x = 2 * 3.14159265358979323846 * (t > HALF ? t - NPHI : t) / NPHI;
    double term = sine ? x : 1, sum = term;
    for (int j = 1; j < 14; ++j) sum += term *= -x * x / (sine ? 2 * j * (2 * j + 1) : (2 * j - 1) * (2 * j));
    return float(sum);
}

// The numbers of a state for a reader that goes through those of one place: matrix [jobs, rows, cols] on the cols spatial nodes, the same for every number. source
// [jobs, numbers, cols, 3]; target [jobs, rows, stride, 4], from the first of the ``stride`` numbers on. All lanes of a warp are at one place, so a zero of the matrix
// spares them the read.
KERNEL arrange(unsigned n, const float *matrix, int rows, int cols, const float *source, int numbers, int stride, float *target) {
    LANE(n);
    const int number = lane % numbers, row = lane / numbers % rows, job = lane / numbers / rows;
    const float *weight = matrix + (size_t(job) * rows + row) * cols, *from = source + (size_t(job) * numbers + number) * cols * 3;
    float sum[3] = {0, 0, 0};
    for (int k = 0; k < cols; ++k) if (weight[k] != 0) take(sum, weight[k], from + k * 3);
    ((float4 *)target)[(size_t(job) * rows + row) * stride + number] = {sum[0], sum[1], sum[2], 0};
}

// Columns [jobs, columns, rows, 3] as the azimuth sectors see them, turned by their own frequency, onto the numbers from ``first`` on of
// arrange's target: sector after sector. partner: 1 at a cosine column (its sine column follows), -1 at a sine column, 0 at one that stands alone
KERNEL turns(unsigned n, const int *frequency, const int *partner, int columns, int rows, const float *held, int first, int stride, float *target) {
    LANE(n);
    const int c = lane % columns, s = lane / columns % NPHI, row = lane / columns / NPHI % rows, job = lane / columns / NPHI / rows, other = partner[c];
    const float *from = held + (size_t(job * columns + c) * rows + row) * 3, angle = 2 * float(PI) * (frequency[c] * s % NPHI) / NPHI;
    float sum[3] = {0, 0, 0};
    take(sum, cosf(angle), from);
    if (other) take(sum, -other * sinf(angle), from + other * rows * 3);
    ((float4 *)target)[size_t(job * rows + row) * stride + first + s * columns + c] = {sum[0], sum[1], sum[2], 0};
}

struct Columns {
    const float *sent;                      // what a column sends into the sector at azimuth 0 [R, nz, width]: colours of A x A nodes, filled up to whole warps
    const int *first;                       // the first column of every azimuth frequency [NPHI / 2 + 2]; cosine and sine in turn where a frequency has both
    int R, nz, A;
    int rows, add;                          // spatial nodes of a job; add: onto what ``values`` holds, or in its place
};

// The outgoing direction nodes, from the numbers of the columns: held [.., R, rows, 3] -> values [.., nz NPHI, rows, A^2, 3]. A lane is an outgoing
// node of one ring and one colour. It adds up the columns frequency by frequency and turns the sums into the values of all sectors.
KERNEL decode(unsigned n, Columns d, const float *held, float *values) {
    LANE(n);
    const int size = d.A * d.A * 3, width = (size + 31) / 32 * 32, x = lane % width;
    if (x >= size) return;
    unsigned rest = lane / width;
    const int ring = rest % d.nz;
    rest /= d.nz;
    const int row = rest % d.rows, job = rest / d.rows, step = d.rows * 3, turn = d.nz * width;
    const float *from = held + (size_t(job) * d.R * d.rows + row) * 3 + x % 3, *sent = d.sent + ring * width + x;
    float C[HALF + 1], S[HALF + 1];
    #pragma unroll
    for (int m = 0; m <= HALF; ++m) {
        const bool pair = m > 0 && 2 * m != NPHI;
        float even = 0, odd = 0;
        for (int k = d.first[m]; k < d.first[m + 1]; k += pair ? 2 : 1) {
            const float a = from[k * step], p = sent[k * turn];
            even += a * p;
            if (pair) {
                const float b = from[(k + 1) * step], q = sent[(k + 1) * turn];
                even += b * q;
                odd += a * q - b * p;
            }
        }
        C[m] = even;
        S[m] = odd;
    }
    float out[NPHI];
    #pragma unroll
    for (int k = 0; k <= HALF; ++k) {                                   // the sectors at k and at -k share their products
        float c = 0, s = 0;
        #pragma unroll
        for (int m = 0; m <= HALF; ++m) { c += C[m] * wave(m * k, false); s += S[m] * wave(m * k, true); }
        out[(NPHI - k) % NPHI] = c - s;
        out[k] = c + s;
    }
    float *target = values + (size_t(job) * d.nz + ring) * NPHI * d.rows * size + row * size + x;
    #pragma unroll
    for (int k = 0; k < NPHI; ++k) { float *at = target + size_t(k) * d.rows * size; *at = d.add ? *at + out[k] : out[k]; }
}
