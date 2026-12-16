// Per-query affine normal inputs for the existing planar/curved descriptors.
// Torch retains its original vector normalization after this kernel.
extern "C" __global__ void normal_input(
    const double* position, const long long* face,
    const long long* metadata, const double* parameter, double* output,
    long long count, long long face_count, long long position_row,
    long long position_column, long long face_stride,
    long long metadata_stride, long long parameter_stride) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const long long f = face[i * face_stride];
    double* result = output + 3 * i;
    if (f < 0 || f >= face_count) {
        result[0] = result[1] = result[2] = 0.0;
        return;
    }
    const bool curved = metadata[f * metadata_stride + 4] != 0;
    const double* normal_or_origin = parameter + f * parameter_stride + 9;
    for (int component = 0; component < 3; ++component) {
        const double k = normal_or_origin[component];
        const double p = position[i * position_row + component * position_column];
        result[component] = curved ? p - k : k;
    }
}
