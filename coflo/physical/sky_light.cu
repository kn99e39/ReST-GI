// The functions of sky_light.cuh, one lane a number (coflo.physical.sky_light.SkyLight: suns, skies, parts).
#include "sky_light.cuh"

using namespace tracer;

FN void put(float *to, vec a) { to[0] = float(a.x), to[1] = float(a.y), to[2] = float(a.z); }

KERNEL suns(unsigned n, Scene scene, SkyLight sky, const float *p, const float *r, float *d, float *L, float *pdf, int *light) {
    LANE(n);
    const float *x = r + 3 * size_t(lane);
    const Lit lit = towards_sun(scene, sky, read3(p + 3 * size_t(lane)), x[0], x[1], x[2]);
    put(d + 3 * size_t(lane), lit.d);
    for (int c = 0; c < 3; ++c) L[3 * size_t(lane) + c] = lit.L[c];
    pdf[lane] = float(lit.pdf), light[lane] = lit.light;
}

KERNEL skies(unsigned n, Scene scene, SkyLight sky, const float *view, const float *r, float *d, float *L, float *pdf) {
    LANE(n);
    vec way = {0, 0, 1};
    pdf[lane] = float(from_sky(scene, sky, view, r[2 * size_t(lane)], r[2 * size_t(lane) + 1], way, L + 3 * size_t(lane)));
    put(d + 3 * size_t(lane), way);
}

KERNEL parts(unsigned n, Scene scene, SkyLight sky, const float *d, const float *from, float *L, bool *sun, float *density, int *field) {
    LANE(n);
    const vec way = read3(d + 3 * size_t(lane));
    float *to = L + 3 * size_t(lane);
    escaped(scene, way, to);
    sun[lane] = above(sky, to), density[lane] = float(sun_density(scene, sky, way, from ? read3(from + 3 * size_t(lane)) : vec{0, 0, 0}));
    const vec local = rotated(sky.turn + 9, way);
    real a = atan2(local.x, -local.z) / (2 * PI) - real(.5) / (sky.width - 1);
    const real b = acos(between(local.y, -1_r, 1_r)) / PI;
    a -= floor(a);
    const int i = between(int(a * (sky.width - 1)), 0, sky.width - 2), j = between(int(b * (sky.height - 1)), 0, sky.height - 2);
    field[lane] = j * sky.down / (sky.height - 1) * sky.across + i * sky.across / (sky.width - 1);
}
