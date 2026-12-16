// Exact receiver bin addressing for the current first-hit face and coordinates.
extern "C" __global__ void receiver_address(
    const long long* face, const double* u, const double* v,
    const long long* meta, long long* out, long long count, long long face_count,
    long long sf, long long su, long long sv, double inverse_cell) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const long long f = face[i * sf];
    if (f < 0 || f >= face_count) {
        out[i] = -1;
        return;
    }
    const long long* m = meta + f * 3;
    const double x = u[i * su] * inverse_cell;
    const double y = v[i * sv] * inverse_cell;
    out[i] = x >= 0 && x < m[0] && y >= 0 && y < m[1]
        ? m[2] + __double2ll_rd(y) * m[0] + __double2ll_rd(x) : -1;
}
