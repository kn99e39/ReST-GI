"""scout_lib.py: what the scout's measurements of the moving Dining Room share: the composition of coflo.transport.compose.coflo_total taken up to what its last
coupling sends, the rows of a state patch by patch, C of some entries alone."""

import numpy as np
import torch
from coflo.physical.interop import make_room
from coflo.rendering.transport_camera import TransportCamera
from coflo.transport.compose import _Chains
from coflo.transport.readout import assembled


def pieces(x):
    """[(patches, their rows [n, numbers])] of a split state, of a read state on split rows, or of [NP, ..] numbers."""
    if isinstance(x, torch.Tensor):
        return [(torch.arange(len(x), device="cuda"), x.reshape(len(x), -1))]
    if hasattr(x, "readout"):
        r = x.readout
        if x.base is not None or x.numbers is None:
            raise NotImplementedError("a read state with domain rows, or one whose direction nodes are written")
        return [(r.flat_patch, x.flat.reshape(len(r.flat_patch), -1))] + [(lobe.patches, z.reshape(len(lobe), -1)) for lobe, z in zip(r.lobes, x.numbers)]
    if x.full is not None:
        raise NotImplementedError("full patches")
    split = x.split
    return [(split.flat_patches, x.flat.reshape(len(split.flat_patches), -1))] + [(p.patches, z.reshape(len(p), -1)) for p, z in zip(split.parts, x.held)]


def sums(NP, new, old=None, chunk=1 << 25):
    """[4, NP] (float64, device): per patch the sums of squares of new, of old and of new - old, and the number of values that differ. old: pieces as new, or their
    rows alone. Rows on the host are brought over piece by piece."""
    out = torch.zeros((4, NP), dtype=torch.float64, device="cuda")
    for k, (patches, x) in enumerate(new):
        n, per = x.shape
        step = max(1, chunk // max(per, 1))
        for a in range(0, n, step):
            at = slice(a, a + step)
            xs = x[at].to("cuda").double()
            out[0].index_add_(0, patches[at], xs.pow(2).sum(1))
            if old is not None:
                ys = (old[k][1] if isinstance(old[k], tuple) else old[k])[at].to("cuda").double()
                out[1].index_add_(0, patches[at], ys.pow(2).sum(1))
                out[2].index_add_(0, patches[at], (xs - ys).pow(2).sum(1))
                out[3].index_add_(0, patches[at], (xs != ys).sum(1).double())
    return out


def level(NP, area, new):
    """[NP] (float64, device): the level that a patch would have at the mean of the patches that hold the same kind of numbers: for every piece of the state the sum of
    the rows' norms over the sum of their areas, times the patch's area; the squares of the pieces of a patch add up, and the root is returned."""
    out = torch.zeros(NP, dtype=torch.float64, device="cuda")
    for patches, x in new:
        if len(patches):
            norm = torch.cat([x[a:a + 64].to("cuda").double().pow(2).sum(1) for a in range(0, len(x), 64)]).sqrt()
            out.index_add_(0, patches, (norm.sum() / area[patches].sum() * area[patches]) ** 2)
    return out.sqrt()


def take(mask, new, old):
    """old's rows on the patches of ``mask`` ([NP] bool) become new's (both: pieces on the device)."""
    for (patches, x), (_, y) in zip(new, old):
        rows = torch.nonzero(mask[patches])[:, 0]
        for k in rows.split(256):
            y[k] = x[k]


def apply_rows(C, rows, outgoing, unread=None, into=None):
    """C of these entries alone ([n, 12] int32) on an outgoing state, with the tables of the present poses: a new incident state, or ``into`` written over."""
    rel = C.rel
    data, count = rel.data, rel.count
    rel.data, rel.count = rows, len(rows)
    try:
        return C.apply(outgoing, into, unread=unread, over=into is not None)
    finally:
        rel.data, rel.count = data, count


def senders(r, hook=None):
    """The composition of the renderer r at the carrier's present poses up to what the last coupling sends, in coflo_total's order and with its memory:
    (X = q + G, the incident state that the last coupling writes over, the _Chains, what else was seen: the relation's report, the source state's moments
    [NP, 3, NB 5, 1] and what every patch receives). hook(E, s): may change the generator's state in place before anything is added to it."""
    car, states, C = r.carrier, r.states, r.coupling
    report = C.update()[0]
    r._relation_revision, r.chains.revision = car.pose_revision, None
    geometry = C.patch_geometry(*r.local)
    chain = _Chains(r.chains, car, None, True, r.read)
    s = r.points.add(r.adapter, states.incident(moments=True), r.seed, chain.rows)
    incident = states.global_incident(r.factors, geometry, s)
    if hook is not None:
        hook(incident, s)
    make_room(3 << 30)
    with chain.off(s):
        out = states.respond(s)
    seen = dict(report=report, received=s.received, moments=s.moments.view(car.NP, car.NB, 5, 3).float().permute(0, 3, 1, 2).reshape(car.NP, 3, -1, 1).clone())
    del s
    incident = C.apply(out, incident)
    chain.trace(seen["received"])
    chain.add(incident)
    states.respond(incident, out)
    return out, incident, chain, seen


def read(r, X, incident, chain):
    """The last coupling and the read state: incident = C X on the patches that are read, R held by the renderer for image(). Returns R."""
    C = r.coupling
    C.apply(X, incident, unread=chain.unread, over=True)
    make_room(3 << 30)
    R = r.read.respond(incident)
    if getattr(C, "exposure", None) is not None:
        R.expose(C.exposure)
    assembled(R)
    r.hold(R, chains=True)
    return R


def camera_pass(r, spp, seed):
    """The camera's part of FirstHitRenderer.image by itself: (EMIT + L1 [pixels, 3], the read records, the camera). camera.read(records, R) is the part of a
    state R; the chains must stand at the carrier's poses."""
    scale = getattr(r.spatial, "group_scale", None)
    camera = TransportCamera(r.adapter, r.carrier, spp, seed, batch=spp, material=getattr(getattr(scale, "__self__", scale), "at_hit", None), chains=r.chains)
    base, records = camera.trace_first(max_delta=8, min_lobe="bin")
    return base["EMIT"] + base["L1"], records, camera


def blocks(x, y):
    """(relative L2 of 8 x 8 blocks in percent, both cut at the 99.9th percentile of y; the light of x over that of y - 1 in percent) of two images [h, w, 3]:
    experiments/coflo150/report.py l2."""
    c = np.percentile(y, 99.9)
    a, b = np.minimum(x, c), np.minimum(y, c)
    block = lambda z: z.reshape(z.shape[0] // 8, 8, z.shape[1] // 8, 8, 3).mean((1, 3))
    return float(100 * np.sqrt(((block(a) - block(b)) ** 2).mean()) / block(b).mean()), float(100 * (x.mean() / y.mean() - 1))
