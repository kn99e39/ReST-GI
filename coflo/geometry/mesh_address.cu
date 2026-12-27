// The address of hits on mesh surfaces in their atlas charts, hit by hit: the function of mesh_address.cuh for every lane. See mesh_address.py.
// A hit that the function does not answer is left to the charts (done = false).
#include "mesh_address.cuh"

// surface, triangle, world point, direction away from the surface -> patch, direction bin, q [4] (u, v, zz, pp), cosine: SurfaceCarrier.address
KERNEL address(unsigned n, MeshCharts C, const int *surface, const int *prim, const double *point, const double *toward, long long *patch, long long *bin, double *q, double *cosine, bool *done) {
    LANE(n);
    atlas::Address a;
    done[lane] = atlas::address(C, surface[lane], prim[lane], atlas::at3(point + size_t(lane) * 3), atlas::at3(toward + size_t(lane) * 3), a);
    if (!done[lane]) return;
    for (int k = 0; k < 4; ++k) q[size_t(lane) * 4 + k] = a.q[k];
    patch[lane] = a.patch, bin[lane] = a.bin, cosine[lane] = a.cosine;
}

// the same from the way ``first`` on (atlas::BY_TABLES ..), and which way answered: what the ways are compared by
KERNEL address_by(unsigned n, MeshCharts C, int first, const int *surface, const int *prim, const double *point, const double *toward, long long *patch, long long *bin, double *q, int *way) {
    LANE(n);
    atlas::Address a;
    way[lane] = -1;
    if (!atlas::address(C, surface[lane], prim[lane], atlas::at3(point + size_t(lane) * 3), atlas::at3(toward + size_t(lane) * 3), a, first)) return;
    for (int k = 0; k < 4; ++k) q[size_t(lane) * 4 + k] = a.q[k];
    patch[lane] = a.patch, bin[lane] = a.bin, way[lane] = a.way;
}

// the same with the carrier's rectangles answered too (atlas::located)
KERNEL locate(unsigned n, MeshCharts C, const int *surface, const int *prim, const double *point, const double *toward, long long *patch, long long *bin, double *q, double *cosine, bool *done) {
    LANE(n);
    atlas::Address a;
    done[lane] = atlas::located(C, surface[lane], prim[lane], atlas::at3(point + size_t(lane) * 3), atlas::at3(toward + size_t(lane) * 3), a);
    if (!done[lane]) return;
    for (int k = 0; k < 4; ++k) q[size_t(lane) * 4 + k] = a.q[k];
    patch[lane] = a.patch, bin[lane] = a.bin, cosine[lane] = a.cosine;
}
