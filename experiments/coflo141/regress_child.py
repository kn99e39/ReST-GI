"""WL141 E6 child: tensors of the unchanged primitive path, computed with the `coflo` package found at sys.argv[1].

    python regress_child.py COFLO_ROOT OUT.npz
"""
import sys
from pathlib import Path
sys.path[:0] = [sys.argv[1], str(Path(__file__).parent)]
import numpy as np, torch
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import coflo
assert Path(coflo.__file__).resolve().parents[1] == Path(sys.argv[1]).resolve(), coflo.__file__
import scene141 as S
from coflo.transport.field import AddressField, FunctionalField
from coflo.transport.readout import assemble_values
from coflo.transport.relations import form_factors

fx = S.Fixture("primitive", "rest", sizes=dict(sphere=0.27, cube=0.35), resolution=64)
car = fx.carrier
g = torch.Generator(device="cuda").manual_seed(141600)
field = FunctionalField(car, 5, 3, dtype=torch.float64)
field.values.copy_(torch.rand(field.values.shape, generator=g, dtype=torch.float64, device="cuda") + 0.1)
n = 200_000
patch = torch.randint(0, car.NP, (n,), generator=g, device="cuda")
bins = torch.randint(0, car.NB, (n,), generator=g, device="cuda")
q = torch.rand((n, 4), generator=g, dtype=torch.float64, device="cuda")
out = dict(patches=np.array(car.NP), radiance=field.radiance(patch, bins, q).cpu().numpy())
point, normal, w = car.rays(patch, bins, q)
out["rays"] = torch.cat((point, normal, w), -1).cpu().numpy()
pa, ba, qa, cos = car.address(car.patch_surface[patch], point, w)
out["address"] = torch.cat((pa[:, None].double(), ba[:, None].double(), qa, cos[:, None]), -1).cpu().numpy()
v = field.values.clone()
assemble_values(v, car, field.lattice.sizes)
out["assembled"] = v.cpu().numpy()
out["assembled_radiance"] = FunctionalField(car, 5, 3, values=v, dtype=torch.float64).radiance(patch, bins, q).cpu().numpy()
af = AddressField(car, dtype=torch.float64)
af.values.copy_(torch.rand(af.values.shape, generator=g, dtype=torch.float64, device="cuda"))
sp, sb, sq, sf = af.sample(100_000, torch.Generator(device="cuda").manual_seed(141601))
out["address_sample"] = torch.cat((sp[:, None].double(), sb[:, None].double(), sq, sf.double()), -1).cpu().numpy()
F, open_fraction = form_factors(fx.adapter, car, 64, 141602)
out["form_factors"], out["open_fraction"] = F.cpu().numpy(), open_fraction.cpu().numpy()
np.savez(sys.argv[2], **out)
print("child", sys.argv[1], {k: tuple(np.shape(v)) for k, v in out.items()})
