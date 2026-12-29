"""Intrinsic operators and state layout of a mesh scene (WL140).

Groups are the scene's BSDFs (coflo.physical.mesh_scene.MaterialGroups). A group whose BSDF lies in a learned
material family (diffuse; rough conductor without Fresnel) takes the response of the frozen WL139 Phase C family
compiler; every other group takes the scene's own BSDF as a physical-response operator, which is a labelled oracle
control (brief section 3): no learned claim is made for those materials. arm='oracle' compiles every group from the
scene's BSDF.

For every group the response is compiled twice at the reference angular resolution (7 -> 11); the layout rule reads
the two compilations (coflo.transport.layout.choose_angular), the generator's response descriptors come from their
mean, and the reference operators are then dropped. The operators that the layout applies are compiled at their own
angular node counts.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from coflo.materials.er import ERResponse                               # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups                    # noqa: E402
from coflo.physical.response_sampling import point_response            # noqa: E402
from coflo.transport.generator import response_features                # noqa: E402
from coflo.transport.layout import INCIDENT, OUTGOING, StateLayout, choose_angular, needed_operators  # noqa: E402
from coflo.transport.operator import AngularCompiler, LayoutSpatial, OperatorStore    # noqa: E402

PHASE_C = ROOT / "results/coflo139/phase_c"


def load_compilers():
    """The frozen Phase C family compilers: {family name: (Compiler, Family)}."""
    from coflo.materials import compiler as C
    out = {}
    for name in ("diffuse", "rough_conductor"):
        compiler, family, _ = C.load(PHASE_C / f"{name}_compiler.pt")
        out[name] = (compiler, family)
    return out


def family_of(mi, bsdf):
    """Whether a scene BSDF lies in a learned material family (coflo.materials.families).

    Returns (family, descriptor, factor, note): the family name, the descriptor at which the family compiler is
    evaluated, and an RGB factor on its response; or (None, reason, None, None).

    A family is used only inside its declared domain: a Lambertian reflectance (diffuse), or a GGX rough conductor
    without Fresnel (eta 0, k 1) and with alpha inside the family's range. Reflectance values outside the family's
    range (diffuse reflectance outside [0.02, 0.98], specular reflectance outside [0.05, 1]) are handled through the
    exact linearity of both responses in the reflectance: the compiler is evaluated at the value clipped to the range
    and the response is multiplied by value / clipped value per channel (``factor``; it is 1 inside the range)."""
    from coflo.materials.families import FAMILIES
    text = str(bsdf)
    params = mi.traverse(bsdf)
    keys = list(params.keys())

    def get(suffix):
        hit = [k for k in keys if k == suffix or k.endswith("." + suffix)]
        return params[hit[0]] if len(hit) == 1 else None

    def linear(value, lo, hi):
        value = np.asarray(value, np.float64)
        clipped = np.clip(value, lo, hi)
        factor = value / clipped
        note = None if np.all(factor == 1.) else f"reflectance outside the family range [{lo}, {hi}]: response at the clipped value, scaled linearly"
        return clipped, factor.tolist(), note

    inner = text.split("TwoSided[", 1)[1] if text.lstrip().startswith("TwoSided") else text
    inner = inner.replace("brdf[0] =", "").replace("brdf[1] =", "").strip()
    if inner.startswith("SmoothDiffuse"):
        value, data = get("reflectance.value"), get("reflectance.data")
        if value is not None:
            rgb = np.asarray(value, np.float64).reshape(-1)[:3]
        elif data is not None:
            rgb = np.asarray(data, np.float64).reshape(-1, np.asarray(data).shape[-1])[:, :3].mean(0)
        else:
            return None, "diffuse reflectance of an unsupported kind", None, None
        fam = FAMILIES["diffuse"]
        clipped, factor, note = linear(rgb, fam.LO, fam.HI)
        return "diffuse", clipped.tolist(), factor, note
    if inner.startswith("RoughConductor"):
        fam = FAMILIES["rough_conductor"]
        alpha, eta, k, spec = get("alpha.value"), get("eta.value"), get("k.value"), get("specular_reflectance.value")
        if alpha is None or eta is None or k is None or spec is None:
            return None, "rough conductor with textured or anisotropic parameters", None, None
        eta, k = np.asarray(eta, np.float64).ravel(), np.asarray(k, np.float64).ravel()
        if not (np.all(eta == 0.) and np.all(k == 1.)):
            return None, "conductor with Fresnel", None, None
        if "distribution = ggx" not in inner:
            return None, "rough conductor with a Beckmann distribution (the family is GGX)", None, None
        alpha = float(np.asarray(alpha).ravel()[0])
        if not fam.ALPHA[0] <= alpha <= fam.ALPHA[1]:
            return None, f"rough conductor with alpha {alpha:g} outside the family range {list(fam.ALPHA)}", None, None
        clipped, factor, note = linear(np.asarray(spec, np.float64).reshape(-1)[:3], *fam.SPEC)
        return "rough_conductor", [alpha] + clipped.tolist(), factor, note
    return None, inner.split("[")[0].strip(), None, None


def albedo(carrier, K, a_in):
    """RGB flux leaving per unit flux arriving, for an incident radiance that is the same in every direction."""
    m = (carrier.bin_projected[:, None].double() * torch.outer(*(2 * [_volume_t(a_in, carrier.device)])).reshape(1, -1)).reshape(-1)
    return ((K.double().sum(1) * m[None, :]).sum(1) / m.sum()).tolist()


def _volume_t(nodes, device):
    v = torch.full((nodes,), 1. / (nodes - 1), dtype=torch.float64, device=device)
    v[0] *= .5
    v[-1] *= .5
    return v


class SurfaceGroups(MaterialGroups):
    """The material groups of an adapter whose scene may hold dielectric objects (coflo.physical.optical_scene). Their boundaries have no surface
    operator: their patches are in group -1, listed in ``border``, and their BSDFs make no group."""

    def __init__(self, adapter, carrier):
        super().__init__(adapter, carrier)
        glass = {d["shape_id"] for d in getattr(adapter, "dielectrics", None) or []}
        is_glass = [s.shape_id in glass for s in adapter.specs]
        self.border = torch.nonzero(torch.tensor(is_glass, device=carrier.device)[carrier.patch_surface])[:, 0]
        if glass:
            surfaces, own = ({int(g) for g, on in zip(self.of_spec, is_glass) if on is kind} for kind in (False, True))
            first = min(own)
            if surfaces & own or max(surfaces) > first:         # the adapter lists its dielectric objects last
                raise ValueError("the groups of the dielectric objects are not the last ones")
            self.patch_group[self.border] = -1                  # group -1 reads the last entry of ``textured``: that of the glass
            self.info = self.info[:first]


class SceneMaterials:
    """Groups, responses and the state layout of one mesh scene configuration."""

    def __init__(self, adapter, carrier, rule, *, arm="family", compilers=None, log=print):
        self.adapter, self.carrier, self.rule, self.arm = adapter, carrier, rule, arm
        self.groups = SurfaceGroups(adapter, carrier)
        self.border = self.groups.border    # patches of dielectric boundaries: they stay on the reference lattices
        self.group_scale = self.groups.group_scale
        self.reps = self.groups.representatives(per_group=1, seed=rule["seed"])
        self.binds, self.sources = {}, {}
        mi = adapter.mi
        for g, info in enumerate(self.groups.info):
            family, descriptor, factor, note = family_of(mi, self.groups.bsdfs[g])
            info["family"], info["descriptor"], info["factor"], info["family_note"] = family, descriptor, factor, note
            if arm == "family" and family is not None:
                compiler, fam = compilers[family]
                state = compiler.states(fam, np.asarray([descriptor]))[0]
                self.binds[g] = (lambda st, a: (lambda si, active: ERResponse(st, arm=a)))(state, fam.arm)
                self.sources[g] = f"phase_c {family} compiler"
                # the family response is compiled at the group descriptor; a diffuse group is divided by it
                info["unit_scale"] = list(descriptor) if family == "diffuse" else [1., 1., 1.]
            else:
                self.binds[g] = None
                self.sources[g] = "oracle (scene BSDF)"
                info["unit_scale"] = None
            info["operator"] = self.sources[g]
        self.log = log

    def _compile(self, g, a_in, a_out, per_node, seed, k=0, oracle=False):
        comp = AngularCompiler(self.carrier.nz, self.carrier.nphi, a_in, a_out)
        p, q, sc = self.reps[g][0]
        info = self.groups.info[g]
        bound = self.binds[g] is not None and not oracle
        kw = dict(bind=self.binds[g]) if bound else {}
        if bound and info["family"] == "diffuse" and not info["textured"]:
            sc = [1., 1., 1.]               # untextured: the operator carries the albedo, the scale is 1
        elif bound and info["family"] == "diffuse":
            sc = info["unit_scale"]         # textured: unit operator, the texel albedo is the scale
        K = comp.compile([point_response(self.adapter, self.carrier, p, q, sc, seed=17 + k, **kw)], per_node,
                         seed=seed + 7 * g + 1000003 * k)
        if bound and not info["textured"] and info["factor"] is not None and any(f != 1. for f in info["factor"]):   # textured: unit operator
            K = K * torch.tensor(info["factor"], dtype=K.dtype, device=K.device)[:, None, None]
        return K

    def decide_layout(self, patch_size, fixed=None):
        """Runs the angular rule on every group and builds the layout. Returns (layout, features, table)."""
        rule = self.rule
        fixed = self.border if fixed is None else fixed
        nodes, table, features = {}, {}, {}
        for g in sorted(self.reps):
            K = [self._compile(g, INCIDENT[1], OUTGOING[1], rule["per_node"], rule["seed"], k) for k in range(2)]
            nodes[g], table[g] = choose_angular(self.carrier, K[0], K[1], INCIDENT[1], OUTGOING[1], rule["tolerance"],
                                                tuple(rule["ladder_in"]), tuple(rule["ladder_out"]))
            features[g] = response_features((K[0] + K[1]) / 2)
            info = self.groups.info[g]
            info["albedo"] = albedo(self.carrier, (K[0] + K[1]) / 2, INCIDENT[1])
            if self.binds[g] is not None:   # learned family operator: the scene BSDF's own albedo beside it
                info["albedo_bsdf"] = albedo(self.carrier, self._compile(g, 2, 2, rule["per_node"], rule["seed"], 2, oracle=True), 2)
                if info["family"] == "diffuse" and info["textured"]:
                    info["albedo_bsdf_note"] = "family operator is the unit response; the BSDF value is at the representative point"
            del K
            torch.cuda.empty_cache()
            self.log(f"group {g} {self.groups.info[g]['bsdf']} {self.groups.info[g]['id']} -> nodes {nodes[g]}")
        layout = StateLayout.from_groups(self.carrier, self.groups.coverage(), nodes, patch_size=patch_size, fixed=fixed,
                                         rule=rule)
        self.nodes, self.table, self.features = nodes, table, features
        return layout, features, table

    def layout(self, patch_size, store, fixed=None):
        """decide_layout, decided once per scene and arm: the group node counts, error table and response descriptors
        are kept in ``store`` and reused by later processes (both halves of a run use one layout)."""
        store = Path(store)
        fixed = self.border if fixed is None else fixed
        if store.exists():
            d = torch.load(store, map_location="cuda", weights_only=False)
            self.nodes, self.table, self.features = d["nodes"], d["table"], d["features"]
            return StateLayout.from_groups(self.carrier, self.groups.coverage(), self.nodes, patch_size=patch_size,
                                           fixed=fixed, rule=self.rule)
        layout, _, _ = self.decide_layout(patch_size, fixed)
        torch.save(dict(nodes=self.nodes, table=self.table, features=self.features), store)
        return layout

    def operators(self, layout, spatial, per_node, seed, host=False):
        """{(group, a_in, a_out): K} for the layout; host: kept in host memory and staged to the device on use."""
        if not host:
            return {(g, a, b): self._compile(g, a, b, per_node, seed) for g, a, b in needed_operators(layout, spatial)}
        store = OperatorStore()
        for g, a, b in needed_operators(layout, spatial):
            store[(g, a, b)] = self._compile(g, a, b, per_node, seed).cpu()
            torch.cuda.empty_cache()
        return store

    def describe(self):
        return [{k: v for k, v in info.items() if k != "text"} | dict(
            nodes=list(self.nodes[g]) if hasattr(self, "nodes") and g in self.nodes else None,
            errors=self.table.get(g) if hasattr(self, "table") else None,
            patches=int((self.groups.patch_group == g).sum())) for g, info in enumerate(self.groups.info)]
