"""one.py FLOOR_SIZE PILLAR_SIZE [clusters|plain] [lift]: one pillar (0.9 x 4.4 x 0.45) on a floor of 20 m, reflectance .5 and .7, under an even sky: ours with every order by the height on its front, against path tracing"""
import json, os, sys
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo158"]
import ship as S, mitsuba as mi, numpy as np, torch
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
floor, pillar, how, lift = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "clusters", float(sys.argv[4]) if len(sys.argv) > 4 else 0.
SLAB = os.environ.get("SLAB"); FLOOR = '<shape type="cube" id="Floor"><transform name="to_world"><scale x="10" y=".0228" z="10"/><translate y="-.0228"/></transform><ref id="FloorBSDF"/></shape>' if SLAB else '<shape type="rectangle" id="Floor"><transform name="to_world"><scale x="10" y="10"/><rotate x="1" angle="-90"/></transform><ref id="FloorBSDF"/></shape>'
TAG = os.environ.get("TAG", ""); X = "C:/Projects/ReST-GI/results/spaceship/three/foot/scene.xml"
open(X, "w").write(f'''<scene version="3.0.0"><default name="resx" value="160"/><default name="resy" value="240"/><integrator type="path"><integer name="max_depth" value="40"/></integrator>
<sensor type="perspective"><float name="fov" value="20"/><transform name="to_world"><lookat origin="0, .9, 6" target="0, .75, 0" up="0, 1, 0"/></transform><film type="hdrfilm"><integer name="width" value="$resx"/><integer name="height" value="$resy"/><rfilter type="box"/></film><sampler type="independent"/></sensor>
<emitter type="constant"><rgb name="radiance" value="1, 1, 1"/></emitter>
<bsdf type="twosided" id="FloorBSDF"><bsdf type="diffuse"><rgb name="reflectance" value=".5, .5, .5"/></bsdf></bsdf><bsdf type="twosided" id="PillarBSDF"><bsdf type="diffuse"><rgb name="reflectance" value=".7, .7, .7"/></bsdf></bsdf>
{FLOOR}
<shape type="cube" id="Pillar_00"><transform name="to_world"><scale x="0.45" y="2.2" z="0.225"/><translate x="0" y="{2.2 + lift}" z="0"/></transform><ref id="PillarBSDF"/></shape></scene>''')
P = S.scenes.protocol(S.scenes.ROOT / "experiments/coflo140/atlas_spaceship.json"); P.pop("glass", None); P.update(sizes=dict(Floor=floor, Pillar_00=pillar), surface_budget=None, patch_size=pillar)
S.scenes.SCENES["spaceship"] = dict(path=X, resolution=(160, 240)); S.KEPT = S.Path("C:/Projects/ReST-GI/results/spaceship/three/foot/kept"); s = object.__new__(S.Ship)
s.P, s.glass, s.adapter = P, False, S.scenes.adapter(P, mi); s.carrier = car = S.SurfaceCarrier(s.adapter.specs, device="cuda"); s.groups = S.MaterialGroups(s.adapter, car); s.clear = torch.zeros(car.NP, dtype=torch.bool, device="cuda"); s.compile()
def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=16, **k)
F.coflo_total = every
r = s.renderer(None, reconstructor=None, **({} if how == "clusters" else dict(clusters=False)))
for _ in range(3): r.update()
x = np.mean([r.image(64, 100 + 7 * k)[0].cpu().numpy().reshape(240, 160, 3) for k in range(4)], 0).mean(2)
y = np.mean([np.array(mi.render(s.adapter.mitsuba_scene, spp=1024, seed=k)).reshape(240, 160, -1)[..., :3] for k in range(4)], 0).mean(2)
f, e = 240 / 2 / np.tan(np.radians(10) * 1.5) if False else None, None
row = lambda v: v[:, 66:94].mean(1); a, b = row(x), row(y); on = [k for k in range(240)]
np.savez(f"C:/Projects/ReST-GI/results/spaceship/three/foot/{'slab_' if SLAB else ''}{TAG}{how}_{floor:g}_{pillar:g}_{lift:g}.npz", x=x, y=y); print(f"{how} floor {floor} pillar {pillar} lift {lift}: {car.NP} patches; clusters {r.coupling.rel.__class__.__name__}; ours / traced down the middle, every 8 rows: " + " ".join("%.3f" % (a[k:k + 8].mean() / b[k:k + 8].mean()) for k in range(0, 240, 8)), flush=True)
sys.stdout.flush(); os._exit(0)
