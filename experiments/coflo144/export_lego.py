import bpy, sys, numpy as np
out = sys.argv[-1]
ob = bpy.data.objects["Lego"]
print("modifiers", [(m.name, m.type) for m in ob.modifiers], "mw", [list(r) for r in ob.matrix_world])
me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
me.calc_loop_triangles()
nv, nt, nl = len(me.vertices), len(me.loop_triangles), len(me.loops)
def get(coll, attr, n, t): 
    a = np.empty(n, t); coll.foreach_get(attr, a); return a
V = get(me.vertices, "co", nv * 3, np.float32).reshape(-1, 3)
F = get(me.loop_triangles, "vertices", nt * 3, np.int32).reshape(-1, 3)
L = get(me.loop_triangles, "loops", nt * 3, np.int32).reshape(-1, 3)
M = get(me.loop_triangles, "material_index", nt, np.int32)
P = get(me.loop_triangles, "polygon_index", nt, np.int32)
N = get(me.corner_normals, "vector", nl * 3, np.float32).reshape(-1, 3)
uv = {l.name: get(l.data, "uv", nl * 2, np.float32).reshape(-1, 2) for l in me.uv_layers}
np.savez(out, V=V, F=F, L=L, M=M, P=P, N=N, mats=np.array([m.name for m in me.materials]), mw=np.array(ob.matrix_world), **{"uv_" + k: v for k, v in uv.items()})
print("exported", nv, nt, nl, [m.name for m in me.materials])
for o in bpy.data.objects: print(o.name, o.type, [round(x, 4) for x in o.location], o.hide_render)
