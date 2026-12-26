// What a response tells apart of the light at a spatial node, and what it sends for it (lobes.py). A state holds these numbers for every
// spatial node, colours innermost: [patches, numbers, nodes, 3].
#include "lobes.cuh"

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
// [jobs, numbers, cols, 3]; target [jobs, rows, stride, 4], from its number ``start`` on. All lanes of a warp are at one place, so a zero of the matrix
// spares them the read.
KERNEL arrange(unsigned n, const float *matrix, int rows, int cols, const float *source, int numbers, int start, int stride, float *target) {
    LANE(n);
    const int number = lane % numbers, row = lane / numbers % rows, job = lane / numbers / rows;
    const float *weight = matrix + (size_t(job) * rows + row) * cols, *from = source + (size_t(job) * numbers + number) * cols * 3;
    float sum[3] = {0, 0, 0};
    for (int k = 0; k < cols; ++k) if (weight[k] != 0) take(sum, weight[k], from + k * 3);
    ((float4 *)target)[(size_t(job) * rows + row) * stride + start + number] = {sum[0], sum[1], sum[2], 0};
}

struct Reads {                              // directions at points of patches, and the numbers of a state that they are read from
    const int *row, *bin;                   // of every read: the row of its patch in the state (< 0: none), the direction's bin
    const float *q;                         // [n, 4]: the place on the patch and in the bin
    const int *op;                          // of every row: its operator
    const long long *begins;                // .. where its numbers begin in ``numbers`` [numbers, S^2, 3]
    const float *numbers;
    const float *rest;                      // the numbers of the columns that an operator of direction nodes has besides (Mirror.rest) ..
    const long long *rests;                 // .. and where those of a row begin
    const float *per, *at_place;            // 1 / area of a row's patch; 1 / volume of a spatial node, [S^2] for all or [rows, S^2]
    int S, own;                             // spatial nodes along an axis; own: every row has its volumes
};

// The radiance of a state at points and directions, one a lane.
KERNEL read(unsigned n, Senders l, Reads r, float *out) {
    LANE(n);
    const int row = r.row[lane];
    if (row < 0) return;
    const float *q = r.q + size_t(lane) * 4;
    const auto inside = [](float x) { return between(x, 0.f, 1.f); };
    const Between u(inside(q[0]) * (r.S - 1), r.S), v(inside(q[1]) * (r.S - 1), r.S), z(inside(q[2]) * (l.A - 1), l.A), p(inside(q[3]) * (l.A - 1), l.A);
    const int SS = r.S * r.S, node = u.k * r.S + v.k;
    const float *place = r.at_place + (r.own ? size_t(row) * SS : 0) + node, *held = r.numbers + r.begins[row] + node * 3;
    const float w[4] = {u.weight(0) * v.weight(0) * place[0], u.weight(0) * v.weight(1) * place[1], u.weight(1) * v.weight(0) * place[r.S], u.weight(1) * v.weight(1) * place[r.S + 1]};
    float L[3] = {0, 0, 0};
    const int nodes = l.lobes[9 * r.op[row] + 6];
    const float *rest = nodes ? r.rest + r.rests[row] + node * 3 : nullptr;
    glance(l, r.op[row], r.bin[lane], z, p, [&](int k, float *x) {
        const float *a = nodes && k >= nodes ? rest + size_t(k - nodes) * SS * 3 : held + size_t(k) * SS * 3, *b = a + r.S * 3;
        for (int c = 0; c < 3; ++c) x[c] = w[0] * a[c] + w[1] * a[c + 3] + w[2] * b[c] + w[3] * b[c + 3];
    }, L);
    for (int c = 0; c < 3; ++c) out[size_t(lane) * 3 + c] = L[c] * r.per[row];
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
