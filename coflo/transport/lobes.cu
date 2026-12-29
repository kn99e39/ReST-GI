// What a response tells apart of the light at a spatial node, and what it sends for it (lobes.py). A state holds these numbers for every
// spatial node, colours innermost: [patches, numbers, nodes, 3].
#include "lobes.cuh"
#include "single_rays.cuh"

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

// Light that has landed by direction, [rows, nodes, values] (a row a patch, its direction nodes, what each holds for the spatial nodes and colours), is zero at most
// direction nodes: a patch sees a source or a caustic in few of them. lit: which nodes hold anything (flags [rows, nodes], zeros before), a lane 16 values of a node.
KERNEL lit(unsigned n, const float *light, int values, int *flags) {
    LANE(n);
    const int tiles = (values + 15) / 16, node = lane / tiles, first = lane % tiles * 16;
    const float *x = light + size_t(node) * values;
    bool any = false;
    for (int k = first; k < least(first + 16, values); ++k) any |= x[k] != 0;
    if (any) flags[node] = 1;
}

// .. and these nodes of every row one after the other (order [rows, nodes]): place [rows, nodes] counts the lit ones up to each node, so its last one of a row is how many there are.
KERNEL line_up(unsigned n, const int *flags, const int *place, int nodes, int *order) {
    LANE(n);
    if (flags[lane]) order[size_t(lane / nodes) * nodes + place[lane] - 1] = lane % nodes;
}

struct Lit {
    const float *light;                     // [rows, nodes, values]
    const int *place, *order;               // see line_up
    int nodes, values;
    const float *columns;                   // [nodes, width]: the incident directions of an operator (E), every row filled up with zeros to whole TILEs
    int R, width;
    const int *of, *to;                     // of every job: its row of the light, and of the target (null: first_of, first_to and the following)
    int first_of, first_to;
    float *target;                          // [.., R, values]
    int add;                                // onto what the target holds, or in its place
};

// The numbers of that light: target[to, k] (+)= sum over the lit nodes d of columns[d, k] light[of, d], in the order of the nodes. A lane is one value of TILE numbers
// of a job: it goes through the list of the job's lit nodes once, and what it reads of the light serves all its numbers. The lanes of a warp read what lies next to
// each other (32 values of a node), and the same columns, four with one read (a read costs as much as some ten products: 1.4 -> 2.8 G products a ms where a patch is lit at 8 % of its nodes).
//
// A number is summed up node after node in single precision. Where neither the light nor the column changes from node to node (a one-number operator under light that is
// the same from everywhere), every step rounds the same way: 7.2e-6 of the sum over 940 nodes and 2.2e-5 over all 3,136, twice what torch's dense product is off by; 8e-7
// where either varies. Sums of 64 nodes at a time, added up then, are off by 5e-7, but the second set of 32 sums costs the lanes of an operator with more than 32
// numbers a third of their speed (300 numbers, 3 % of the nodes lit, 512 patches: 1.04 -> 1.36 ms): left out. The caller sends light at more than 30 % of the nodes
// through the dense product (SplitField.take, LIT_SHARE).
constexpr int TILE = 32;
KERNEL gather_lit(unsigned n, Lit l) {
    LANE(n);
    const int span = (l.values + 31) / 32 * 32, v = lane % span;
    if (v >= l.values) return;
    const unsigned rest = lane / span;
    const int tiles = l.width / TILE, first = rest % tiles * TILE, job = rest / tiles, some = least(TILE, l.R - first);
    const size_t row = l.of ? l.of[job] : l.first_of + job;
    const int count = l.place[row * l.nodes + l.nodes - 1];
    if (!count && l.add) return;
    const int *order = l.order + row * l.nodes;
    const float *x = l.light + row * l.nodes * l.values + v, *columns = l.columns + first;
    float sum[TILE];
    #pragma unroll
    for (int k = 0; k < TILE; ++k) sum[k] = 0;
    for (int j = 0; j < count; ++j) {
        const int d = order[j];
        const float a = x[size_t(d) * l.values];
        const float4 *e = (const float4 *)(columns + size_t(d) * l.width);
        #pragma unroll
        for (int k = 0; k < TILE / 4; ++k) {
            const float4 c = e[k];
            sum[4 * k] += c.x * a;
            sum[4 * k + 1] += c.y * a;
            sum[4 * k + 2] += c.z * a;
            sum[4 * k + 3] += c.w * a;
        }
    }
    float *at = l.target + (size_t(l.to ? l.to[job] : l.first_to + job) * l.R + first) * l.values + v;
    #pragma unroll
    for (int k = 0; k < TILE; ++k) if (k < some) at[size_t(k) * l.values] = l.add ? at[size_t(k) * l.values] + sum[k] : sum[k];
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
// what the row sends at the place q on its patch and in the direction bin: L [3], to be taken by 1 / area
FN void sent_at(const Senders &l, const Reads &r, int row, int bin, const float *q, float *L) {
    const auto inside = [](float x) { return between(x, 0.f, 1.f); };
    const Between u(inside(q[0]) * (r.S - 1), r.S), v(inside(q[1]) * (r.S - 1), r.S), z(inside(q[2]) * (l.A - 1), l.A), p(inside(q[3]) * (l.A - 1), l.A);
    const int SS = r.S * r.S, node = u.k * r.S + v.k;
    const float *place = r.at_place + (r.own ? size_t(row) * SS : 0) + node, *held = r.numbers + r.begins[row] + node * 3;
    const float w[4] = {u.weight(0) * v.weight(0) * place[0], u.weight(0) * v.weight(1) * place[1], u.weight(1) * v.weight(0) * place[r.S], u.weight(1) * v.weight(1) * place[r.S + 1]};
    const int nodes = l.lobes[9 * r.op[row] + 6];
    const float *rest = nodes ? r.rest + r.rests[row] + node * 3 : nullptr;
    glance(l, r.op[row], bin, z, p, [&](int k, float *x) {
        const float *a = nodes && k >= nodes ? rest + size_t(k - nodes) * SS * 3 : held + size_t(k) * SS * 3, *b = a + r.S * 3;
        for (int c = 0; c < 3; ++c) x[c] = w[0] * a[c] + w[1] * a[c + 3] + w[2] * b[c] + w[3] * b[c + 3];
    }, L);
}
KERNEL read(unsigned n, Senders l, Reads r, float *out) {
    LANE(n);
    const int row = r.row[lane];
    if (row < 0) return;
    float L[3] = {0, 0, 0};
    sent_at(l, r, row, r.bin[lane], r.q + size_t(lane) * 4, L);
    for (int c = 0; c < 3; ++c) out[size_t(lane) * 3 + c] = L[c] * r.per[row];
}

struct Sight {                              // the records of a camera (coflo.rendering.kernel_camera), and what a read state (split_states.SplitReadField) answers them with besides Reads
    const int *count;                       // [1]: how many records there are
    int first;                              // the first one of this launch
    const int *patch, *bin, *pixel, *group; // of every record; patch < 0: it has no address (it is left out here); group: the material's, -1: none
    const float *q;                         // [.., 4]: the place on the patch and in the bin
    const float *weight, *scale;            // [.., 3]: what a record counts for; the material's scale at the hit
    const long long *keys;                  // the further rows of patches with several groups: group x patches + patch, sorted
    int further, patches;                   // how many; patches of the carrier
    const long long *slot;                  // of a patch's row and of the further ones: from 0 on the number of a flat one, -1 - k: the k-th of the others; NOBODY: the state was made without it
    long long nobody;
    const float *flat, *nodes;              // [flat rows, S^2, 3]: flux; [flat rows, S^2]: radiance for it
    int *bad;                               // [1]: how many records asked a row that is not there
};
// The state at the records of a camera, onto their pixels: out [pixels, 3] += weight x scale x radiance
KERNEL seen(unsigned n, Senders l, Reads r, Sight s, double *out) {
    const int lane = s.first + int(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= s.first + int(n) || lane >= s.count[0] || s.patch[lane] < 0) return;
    const int patch = s.patch[lane], group = s.group[lane];
    const long long key = (long long)group * s.patches + patch;
    int row = patch;
    if (group >= 0 && s.further) {
        int low = 0, high = s.further;
        while (low < high) { const int k = (low + high) / 2; if (s.keys[k] < key) low = k + 1; else high = k; }
        if (low < s.further && s.keys[low] == key) row = s.patches + low;
    }
    const long long slot = s.slot[row];
    if (slot == s.nobody) { atomicAdd(s.bad, 1); return; }
    const float *q = s.q + size_t(lane) * 4;
    float L[3] = {0, 0, 0}, by = 1;
    if (slot >= 0) {
        const Between u(between(q[0], 0.f, 1.f) * (r.S - 1), r.S), v(between(q[1], 0.f, 1.f) * (r.S - 1), r.S);
        const size_t first = size_t(slot) * r.S * r.S;
        for (int k = 0; k < 4; ++k) {
            const size_t node = first + (u.k + (k >> 1)) * r.S + v.k + (k & 1);
            take(L, u.weight(k >> 1) * v.weight(k & 1) * s.nodes[node], s.flat + node * 3);
        }
    } else sent_at(l, r, int(-1 - slot), s.bin[lane], q, L), by = r.per[-1 - slot];
    const float *w = s.weight + size_t(lane) * 3, *scale = s.scale + size_t(lane) * 3;
    double *to = out + size_t(s.pixel[lane]) * 3;
    for (int c = 0; c < 3; ++c) atomicAdd(to + c, double(L[c] * by * (group >= 0 ? scale[c] : 1.f)) * w[c]);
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

// The numbers of Columns.from_modes from the products of its frequencies: from [frequencies, patches x 3, most x nodes], out [patches, numbers, nodes, 3]; of [numbers, 2]: frequency, place among its columns.
// even [patches, numbers, 3], share [patches, nodes] (or null): besides, light that lies on all nodes of a patch by these shares
KERNEL in_places(unsigned n, const float *from, const int *of, int patches, int numbers, int most, int nodes, const float *even, const float *share, float *out) {
    LANE(n);
    const int p = lane / (numbers * nodes), number = lane / nodes % numbers, node = lane % nodes, row = most * nodes;
    const float *x = from + (size_t(of[2 * number]) * patches + p) * 3 * row + of[2 * number + 1] * nodes + node, *y = even ? even + (size_t(p) * numbers + number) * 3 : nullptr;
    const float a = even ? share[size_t(p) * nodes + node] : 0;
    for (int c = 0; c < 3; ++c) out[size_t(lane) * 3 + c] = even ? x[c * row] + a * y[c] : x[c * row];
}

// ---------------------------------------------------------------------------------------------------- light that lies the same on all nodes of a patch but for the share of each (split_states.Later)
// What a matrix on the nodes makes of the shares: out [jobs, rows, 3] = matrix [jobs or 1, rows, cols] x (share [.., cols] x scale [.., cols, 3], or without it). of [jobs]: the row of a job in these two
KERNEL folded(unsigned n, const float *matrix, int each, int rows, int cols, const int *of, const float *share, const float *scale, float *out) {
    LANE(n);
    const int job = lane / rows, r = lane % rows, at = of ? of[job] : job;
    const float *m = matrix + (size_t(each ? job : 0) * rows + r) * cols, *a = share + size_t(at) * cols, *s = scale ? scale + size_t(at) * cols * 3 : nullptr;
    float sum[3] = {0, 0, 0};
    for (int k = 0; k < cols; ++k) for (int c = 0; c < 3; ++c) sum[c] += m[k] * a[k] * (s ? s[3 * k + c] : 1.f);
    for (int c = 0; c < 3; ++c) out[size_t(lane) * 3 + c] = sum[c];
}
// .. and the numbers of the patches from it: out [jobs, numbers, rows, 3] = light [.., numbers, 3] x folded [jobs, rows, 3]. A lane writes every GROUP-th float of a piece of the state that lies together
constexpr int GROUP = 256, ROUNDS = 4;
KERNEL evenly(unsigned n, const int *of, const float *light, const float *folded, int numbers, int rows, float *out) {
    LANE(n);
    const int size = rows * 3, whole = numbers * size, piece = lane / GROUP, pieces = (whole + GROUP * ROUNDS - 1) / (GROUP * ROUNDS), job = piece / pieces, at = of ? of[job] : job;
    const float *x = light + size_t(at) * numbers * 3, *f = folded + size_t(job) * size;
    float *to = out + size_t(job) * whole;
    for (int r = 0, e = piece % pieces * (GROUP * ROUNDS) + lane % GROUP; r < ROUNDS && e < whole; ++r, e += GROUP) {
        const int number = e / size, place = e - number * size;
        to[e] = f[place] * x[3 * number + place % 3];
    }
}

// The answers of the patches that hold their flux alone: out [patches, OUT, 3] = before (or null: nothing) + matrix x [patches, IN, 3]. Most matrices are one, plain [OUT, IN], by a number for each colour
// (albedo [patches, 3]); of the others row [patches] says which of ``own`` [.., 3, OUT, IN] is theirs (-1: none). hidden: null, or of a patch (of the carrier, patch [patches]) whether it answers nothing
KERNEL flat_answers(unsigned n, const float *plain, const float *albedo, const int *row, const float *own, const int *patch, const bool *hidden, int OUT, int IN, const float *x, const float *before, float *out) {
    LANE(n);
    const int p = lane / OUT, o = lane % OUT, k = row[p];
    float sum[3] = {0, 0, 0};
    if (!hidden || !hidden[patch[p]]) {
        const float *v = x + size_t(p) * IN * 3;
        if (k < 0) {
            for (int i = 0; i < IN; ++i) take(sum, plain[o * IN + i], v + 3 * i);
            for (int c = 0; c < 3; ++c) sum[c] *= albedo[size_t(p) * 3 + c];
        } else {
            const float *m = own + (size_t(k) * 3 * OUT + o) * IN;
            for (int i = 0; i < IN; ++i) for (int c = 0; c < 3; ++c) sum[c] += m[c * OUT * IN + i] * v[3 * i + c];
        }
    }
    for (int c = 0; c < 3; ++c) out[size_t(lane) * 3 + c] = before ? before[size_t(lane) * 3 + c] + sum[c] : sum[c];
}

// ---------------------------------------------------------------------------------------------------- matrices of patches with a covered part
// Jobs of a Weigh (lobes.py) that get another matrix: list [.., 2]: the job, and the row of the table [.., rows, stride] that holds it (its first cols columns; -1: the job's own again, own [jobs, rows,
// cols]). matrix [jobs, rows, cols]; product [jobs, cols x 3, rows x 3]: the same with the colours innermost
KERNEL covered(unsigned n, const int *list, const float *own, const float *table, int rows, int cols, int stride, float *matrix, float *product) {
    LANE(n);
    const int e = lane / (rows * cols), r = lane / cols % rows, c = lane % cols, from = list[2 * e + 1];
    const size_t job = list[2 * e];
    const float x = from < 0 ? own[(job * rows + r) * cols + c] : table[(size_t(from) * rows + r) * stride + c];
    matrix[(job * rows + r) * cols + c] = x;
    float *to = product + (job * cols + c) * 3 * (rows * 3) + 3 * r;
    for (int k = 0; k < 3; ++k) to[k * (rows * 3) + k] = x;
}
// The exposed part of the nodes of some patches: target [.., numbers, N, 3] = table [.., places, N] (its first N places) x source [patches, numbers, N, 3]. list [.., 2]: the patch in the source, the row of
// the table. The target has a row for every entry of the list, or (there) that of the patch
KERNEL uncover(unsigned n, const int *list, const float *table, int places, const float *source, int numbers, int N, int there, float *target) {
    LANE(n);
    const int e = lane / (numbers * N), number = lane / N % numbers, node = lane % N, patch = list[2 * e];
    const float *m = table + (size_t(list[2 * e + 1]) * places + node) * N, *x = source + (size_t(patch) * numbers + number) * N * 3;
    float sum[3] = {0, 0, 0}, *to = target + ((size_t(there ? patch : e) * numbers + number) * N + node) * 3;
    for (int k = 0; k < N; ++k) take(sum, m[k], x + 3 * k);
    for (int c = 0; c < 3; ++c) to[c] = sum[c];
}

// ---------------------------------------------------------------------------------------------------- light that differs from what stands on some patches (split_states.Stood)
// Answers brought up to date: target [.., numbers, rows, 3] = stood + matrix [jobs, 3, rows, cols] x source [.., numbers, cols, 3] on the patches where there is a difference now, or was one before; the
// others keep what they have. patch [jobs]; now, before [patches of the carrier]; of, to: the rows of a job in the source, and in stood and the target (null: its number)
KERNEL renewed(unsigned n, const int *patch, const unsigned char *now, const unsigned char *before, const int *of, const int *to, const float *matrix, int rows, int cols, const float *source, const float *stood, int numbers, float *target) {
    LANE(n);
    const int job = lane / (numbers * rows), number = lane / rows % numbers, r = lane % rows, p = patch[job];
    if (!now[p] && !before[p]) return;
    const size_t at = ((size_t(to ? to[job] : job) * numbers + number) * rows + r) * 3;
    float sum[3] = {0, 0, 0};
    if (now[p]) {
        const float *m = matrix + size_t(job) * 3 * rows * cols + r * cols, *x = source + (size_t(of ? of[job] : job) * numbers + number) * cols * 3;
        for (int k = 0; k < cols; ++k) for (int c = 0; c < 3; ++c) sum[c] += m[c * rows * cols + k] * x[3 * k + c];
    }
    for (int c = 0; c < 3; ++c) target[at + c] = stood[at + c] + sum[c];
}
// Nothing in the rows (values [rows, size]) of the patches that are marked. A block of lanes a row
KERNEL emptied(unsigned n, const int *patch, const unsigned char *marked, int size, float *values) {
#ifndef RAYS
    const int row = blockIdx.x;
    if (!marked[patch[row]]) return;
    for (int k = threadIdx.x; k < size; k += blockDim.x) values[size_t(row) * size + k] = 0;
#endif
}

// ---------------------------------------------------------------------------------------------------- light that arrives in rays one by one
// Rays onto the numbers that a part of a split state holds of the light on its patches (target [patches of the part, R, S^2, 3]): what landing by direction and the product with the
// operator's incident directions make of them together. row, wholes: of the split state (StateSplit.slots, the number of its full patches); of [lobed patches]: the row in the part (-1: in others
// only). E [direction nodes, width]: the incident directions of the R numbers; null: the numbers are the direction nodes. A lane a number and ray (without E a lane a ray).
KERNEL bring(unsigned n, Singles r, const int *row, int wholes, const int *of, const float *E, int R, int width, int S, int A, float *target) {
    LANE(n);
    const int each = E ? R : 1, k = lane / each, number = lane % each;
    if (k >= r.tally[0] || k >= r.room) return;
    const int one = of[-1 - row[r.patch[k]] - wholes];
    if (one < 0) return;
    const float *q = r.place + size_t(k) * 4, *f = r.flux + size_t(k) * 3;
    const Between u(between(q[0], 0.f, 1.f) * (S - 1), S), v(between(q[1], 0.f, 1.f) * (S - 1), S), z(between(q[2], 0.f, 1.f) * (A - 1), A), t(between(q[3], 0.f, 1.f) * (A - 1), A);
    float *mine = target + size_t(one) * R * (S * S * 3);
    float e = 0;
    for (int l = 0; l < 4; ++l) {
        const int node = r.bin[k] * (A * A) + (z.k + (l >> 1)) * A + t.k + (l & 1);
        const float w = z.weight(l >> 1) * t.weight(l & 1);
        if (E) e += w * E[size_t(node) * width + number];
        if (E && l < 3) continue;
        for (int m = 0; m < 4; ++m)
            give(mine + (size_t(E ? number : node) * (S * S) + (u.k + (m >> 1)) * S + v.k + (m & 1)) * 3, (E ? e : w) * u.weight(m >> 1) * v.weight(m & 1), f);
    }
}

// The same for many rays on the patches of a part whose numbers are columns. They are sorted by the cell between four spatial nodes that they arrive in, cell after cell of patch after patch: sorted [rays, 8]: the
// direction node before the ray (bits), the way from there to the next ones (2), the way between the spatial nodes (2), the flux; first [cells of all patches + 1]. A lane then adds up one number over the rays of
// one cell, and gives it to the four nodes at the end
FN int cell_of(const Singles &r, const int *row, int wholes, const int *of, int S, int k) {
    const int one = of[-1 - row[r.patch[k]] - wholes];
    const float *q = r.place + size_t(k) * 4;
    return one < 0 ? -1 : (one * (S - 1) + Between(between(q[0], 0.f, 1.f) * (S - 1), S).k) * (S - 1) + Between(between(q[1], 0.f, 1.f) * (S - 1), S).k;
}
KERNEL count_cells(unsigned n, Singles r, const int *row, int wholes, const int *of, int S, int *count) {
    LANE(n);
    const int at = int(lane) < r.tally[0] && int(lane) < r.room ? cell_of(r, row, wholes, of, S, lane) : -1;
    if (at >= 0) atomicAdd(count + at, 1);
}
KERNEL sort_rays(unsigned n, Singles r, const int *row, int wholes, const int *of, int S, int A, int *next, float *sorted) {
    LANE(n);
    const int at = int(lane) < r.tally[0] && int(lane) < r.room ? cell_of(r, row, wholes, of, S, lane) : -1;
    if (at < 0) return;
    const float *q = r.place + size_t(lane) * 4, *f = r.flux + size_t(lane) * 3;
    const Between u(between(q[0], 0.f, 1.f) * (S - 1), S), v(between(q[1], 0.f, 1.f) * (S - 1), S), z(between(q[2], 0.f, 1.f) * (A - 1), A), t(between(q[3], 0.f, 1.f) * (A - 1), A);
    float4 *to = (float4 *)sorted + size_t(atomicAdd(next + at, 1)) * 2;
    to[0] = {__int_as_float(r.bin[lane] * (A * A) + z.k * A + t.k), z.f, t.f, u.f}, to[1] = {v.f, f[0], f[1], f[2]};
}
KERNEL bring_many(unsigned n, const int *first, const float *sorted, const float *E, int R, int width, int S, int A, float *target) {
    LANE(n);
    const int cell = lane / width, number = lane % width, last = first[cell + 1];
    if (number >= R || first[cell] == last) return;
    float sum[4][3] = {};
    for (int k = first[cell]; k < last; ++k) {
        const float4 a = ((const float4 *)sorted)[2 * size_t(k)], b = ((const float4 *)sorted)[2 * size_t(k) + 1];
        const float *e = E + size_t(__float_as_int(a.x)) * width + number;
        const float w = (1 - a.y) * ((1 - a.z) * e[0] + a.z * e[width]) + a.y * ((1 - a.z) * e[A * width] + a.z * e[(A + 1) * width]);
        const float f[3] = {w * b.y, w * b.z, w * b.w}, at[4] = {(1 - a.w) * (1 - b.x), (1 - a.w) * b.x, a.w * (1 - b.x), a.w * b.x};
        #pragma unroll
        for (int m = 0; m < 4; ++m) for (int c = 0; c < 3; ++c) sum[m][c] += at[m] * f[c];
    }
    const int cells = (S - 1) * (S - 1), one = cell / cells, node = cell % cells / (S - 1) * S + cell % (S - 1);
    float *to = target + ((size_t(one) * R + number) * (S * S) + node) * 3;
    for (int m = 0; m < 4; ++m) for (int c = 0; c < 3; ++c) atomicAdd(to + ((m >> 1) * S + (m & 1)) * 3 + c, sum[m][c]);
}
