"""Fit descriptor-conditioned boundary operators from independent local targets."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "results/coflo138b/primary"
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def add(*directories):
    for name in directories:
        sys.path.insert(0, str(HERE.parent / name))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def record(name, data):
    path = RAW / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save(name, **data):
    path = RAW / (name + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return digest(path)


def descriptor_space(d):
    x = np.array(d, dtype=float, copy=True)
    x[:, [0, 2, 9]] = np.log(x[:, [0, 2, 9]])
    return x


def coating_features(x, z):
    # Smooth descriptor conditioning with a linear trend and positive-distance RBFs.
    sq = np.sum((x[:, None]-z[None, :])**2, axis=-1)
    return np.column_stack((np.ones(len(x)), x, np.exp(-sq/(2*2.0**2))))


def decode_coat(checkpoint, d):
    x = (descriptor_space(np.atleast_2d(d))-checkpoint["mean"])/checkpoint["std"]
    field = coating_features(x, checkpoint["descriptors"]) @ checkpoint["weights"]
    return np.maximum(field.reshape(*checkpoint["grid"], 3), 0).astype(np.float32)


def coating_dirs(grid, warp):
    # Same reciprocal half/difference chart as the runtime, with a roughness-normalized peak.
    h = np.arctan(warp*np.tan(np.minimum(grid[:, 0], .99999)*np.pi/2))
    h = np.clip(h, 1e-5, np.pi/2-1e-3)
    d = np.clip(grid[:, 1]*np.pi/2, 1e-5, np.pi/2-1e-3)
    sh, ch, sd, cd = np.sin(h), np.cos(h), np.sin(d), np.cos(d)
    az = np.minimum(1, ch*cd/(sh*sd))*np.minimum(grid[:, 2], .9995)
    t = np.stack((az*ch, np.sqrt(1-az*az), -az*sh), axis=1)*sd[:, None]
    hn = np.stack((sh, np.zeros_like(sh), ch), axis=1)*cd[:, None]
    return hn+t, hn-t


def fit_coat():
    from scipy.ndimage import gaussian_filter

    add("fnto_compiled84", "fnto_compiled83", "ecro_mch130")
    import render84 as ref
    import data81 as teacher
    from conditioned130 import CoatingKernel
    from material130 import rgb, vector

    start = time.perf_counter()
    ref.dr.set_flag(ref.dr.JitFlag.LoopRecord, True)
    teacher.LANES = 1 << 20
    s = P["coating"]
    rng = np.random.default_rng(P["training_seed"])
    grid = np.stack(np.meshgrid(*(np.linspace(0, 1, n) for n in s["grid"]), indexing="ij"), -1).reshape(-1, 3)
    with np.load(ROOT / "results/coflo138/wl84_wl101/primary/original_wl83_materials/materials83.npz") as archive:
        original = np.stack((archive["test83_iid"][1], archive["test83_iid"][0], archive["test83_hard"][1]))
    pool = teacher.sample_box(rng, 2000)
    # A deterministic local design covers the original fixture neighborhood and wider population.
    space = descriptor_space(pool)
    scale = space.std(0)
    distance = np.sum(((space[:, None]-descriptor_space(original)[None, :])/scale)**2, axis=-1)
    ids = list(dict.fromkeys(np.argsort(distance, axis=0)[:8].T.flatten()))
    remaining = np.setdiff1d(np.arange(len(pool)), ids)
    ids += rng.choice(remaining, s["train_descriptors"]-len(ids), replace=False).tolist()
    train = pool[ids]
    held_ids = rng.choice(np.setdiff1d(np.arange(len(pool)), ids), s["independent_held_descriptors"], replace=False)
    assert not any(np.any(np.all(d == train, axis=1)) for d in original)
    x = descriptor_space(train)
    mean, std = x.mean(0), x.std(0)
    x = (x-mean)/std
    basis = coating_features(x, x)
    y = []
    for j, d in enumerate(train):
        i, o = coating_dirs(grid, min(1., d[1]*d[9]))
        fa, fb = teacher.ref_eval(d[None], np.zeros(len(i), dtype=np.uint32), i, o, s["walks"],
                                  P["training_seed"]+j, max_depth=64)
        outer = CoatingKernel(np.zeros((2,2,2,3)), d)
        f = (.5*(fa+fb)-np.asarray(outer.outer(vector(i), vector(o)))[:, None])/o[:,2,None]
        f = gaussian_filter(np.maximum(f,0).reshape(*s["grid"],3), (.35,.35,.35,0))
        y.append(f.ravel())
        if j % 8 == 0:
            print("coating descriptor", j+1, "/", len(train), flush=True)
    penalty = np.eye(basis.shape[1])*s["ridge"]
    penalty[0,0] = 0.
    weights = np.linalg.solve(basis.T@basis+penalty, basis.T@np.asarray(y))
    model = dict(mean=mean, std=std, descriptors=x, weights=weights.astype("f"), grid=s["grid"])
    ck = save("coat", **model)
    rows = []
    names = P["fixtures"]["wl84"]["cases"]+[f"held_{j}" for j in held_ids]
    for j, (name, d) in enumerate(zip(names, np.concatenate((original, pool[held_ids])), strict=True)):
        rg = np.random.default_rng(P["held_seed"]+j)
        wi = teacher.uniform_dirs(rg.random((s["held_pairs"],2)))
        wo, q, use = teacher.mixture(np.broadcast_to(d, (len(wi),len(d))),wi,rg)
        wi, wo, q = wi[use], wo[use], q[use,None]
        ha, hb = teacher.ref_eval(d[None],np.zeros(len(wi),dtype=np.uint32),wi,wo,s["held_walks"],P["held_seed"]+40+j,max_depth=64)
        fitted = CoatingKernel(decode_coat(model,d), d)
        a, b = ha/q, hb/q
        pred = rgb(fitted.eval(vector(wi), vector(wo)))/q
        expected = .5*(a+b)
        norm = np.linalg.norm(expected)
        e = float(np.sum((pred-a)*(pred-b))/norm**2)
        row = dict(name=name, descriptor=d.tolist(), held_queries=len(wi), energy_ratio=float(pred.sum()/expected.sum()),
                   raw_l2=float(np.linalg.norm(pred-expected)/norm), split_noise=float(np.linalg.norm(a-b)/(2*norm)),
                   signed_debiased_sq=e, debiased_l2=float(np.sqrt(max(0,e))))
        rows.append(row)
        print(name, row["debiased_l2"], row["energy_ratio"], flush=True)
    record("coat_fit", dict(train=train.tolist(), held=rows, seconds=time.perf_counter()-start,
                            checkpoint=ck, learned_coefficients=int(weights.size)))


def fit_surface():
    start = time.perf_counter()
    s = P["surface"]
    rng = np.random.default_rng(P["training_seed"]+1)
    x = rng.uniform(0,1,(s["diffuse_descriptors"],3))
    z = rng.uniform(0,1,(len(x), 16))
    # Cosine-profile coefficients learned from local physical responses divided by the exact profile.
    target = ((x[:,None]*z[...,None]/np.pi)/(z[...,None]/np.pi)).mean(1)
    affine = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)),target,rcond=None)[0]
    nodes = np.linspace(0,1,s["mask_grid"])
    a,b = np.meshgrid(nodes,nodes,indexing="ij")
    correlated = 2*a*b/np.maximum(a+b,1e-30)
    separable = 4*a*b/((1+a)*(1+b))
    ck = save("surface", affine=affine, correlated=correlated.astype("f"), separable=separable.astype("f"))

    test = np.random.default_rng(P["held_seed"])
    alpha = np.exp(test.uniform(np.log(.004),np.log(.97),(s["glossy_held_queries"],2)))
    cos = test.uniform(.0001,1,alpha.shape)
    u = cos/np.sqrt(cos*cos+alpha*alpha*(1-cos*cos))
    a,b = u.T
    target = (2*a*b/(a+b), 4*a*b/((1+a)*(1+b)))
    q = u*(len(nodes)-1)
    index = np.minimum(q.astype(int),len(nodes)-2)
    f = q-index
    pred = [sum((f[:,0] if j else 1-f[:,0])*(f[:,1] if k else 1-f[:,1])*v[index[:,0]+j,index[:,1]+k]
                for j in (0,1) for k in (0,1)) for v in (correlated,separable)]
    errors = [float(np.linalg.norm(a-b)/np.linalg.norm(b)) for a,b in zip(pred,target)]
    color = test.uniform(0,1,(8192,3))
    record("surface_fit", dict(checkpoint=ck, seconds=time.perf_counter()-start, training_diffuse=x.tolist(),
                              held_diffuse_l2=float(np.linalg.norm(np.column_stack((np.ones(len(color)),color))@affine-color)/np.linalg.norm(color)),
                              held_roughness_queries=len(alpha), correlated_l2=errors[0], separable_l2=errors[1],
                              learned_coefficients=int(affine.size+correlated.size+separable.size)))


def medium_histogram(optical, albedos, incidence, samples, seed):
    import torch

    s = P["medium"]
    e0,e1 = s["exit_grid"]
    w0,w1 = s["direction_grid"]
    output = e0*e1*w0*w1
    device = "cuda"
    rg = torch.Generator(device=device).manual_seed(seed)
    result = torch.zeros((len(incidence)*output, len(albedos)), device=device)
    colors = torch.tensor(albedos, dtype=torch.float32, device=device)
    a = torch.repeat_interleave(torch.tensor(incidence, dtype=torch.float32, device=device), samples)
    ix = torch.arange(len(a), device=device)//samples
    p = torch.zeros((len(a),3),device=device)
    p[:,2] = 1.
    w = torch.stack((torch.sqrt(1-a*a),torch.zeros_like(a),-a),-1)
    for order in range(s["max_collisions"]+1):
        dot = (p*w).sum(-1)
        length = -dot+torch.sqrt(torch.clamp(dot*dot+1.-(p*p).sum(-1),min=0))
        free = -torch.log(torch.rand(len(ix),generator=rg,device=device).clamp_min(1e-9))/optical
        stay = free < length
        if order:
            escaped = ~stay
            normal = torch.nn.functional.normalize(p[escaped]+w[escaped]*length[escaped,None])
            wo = w[escaped]
            px = torch.atan2(normal[:,1],normal[:,0])
            zz = (normal[:,2]*.5+.5)
            tangent = torch.stack((normal[:,2]*torch.cos(px),normal[:,2]*torch.sin(px),
                                   -torch.sqrt(torch.clamp(1-normal[:,2]**2,min=0))),-1)
            bitangent = torch.stack((-torch.sin(px),torch.cos(px),torch.zeros_like(px)),-1)
            dx = torch.atan2((wo*bitangent).sum(-1),(wo*tangent).sum(-1))
            dz = (wo*normal).sum(-1)
            bins = [torch.clamp((q*n).long(),0,n-1) for q,n in ((zz,e0),((px+np.pi)/(2*np.pi),e1),
                                                               (dz,w0),((dx+np.pi)/(2*np.pi),w1))]
            index = (((ix[escaped]*e0+bins[0])*e1+bins[1])*w0+bins[2])*w1+bins[3]
            result.index_add_(0,index,colors.pow(order)[None,:].expand(len(index),-1))
        ix = ix[stay]
        if not len(ix):
            break
        p = p[stay]+w[stay]*free[stay,None]
        uv = torch.rand((len(ix),2),generator=rg,device=device)
        z, phi = 1.-2*uv[:,0], 2*np.pi*uv[:,1]
        r = torch.sqrt(torch.clamp(1-z*z,min=0))
        w = torch.stack((r*torch.cos(phi),r*torch.sin(phi),z),-1)
    return (result.reshape(len(incidence),e0*e1,w0*w1,-1)/samples).cpu().numpy()


def bracket(nodes, x):
    if not nodes[0] <= x <= nodes[-1]:
        raise ValueError(f"Descriptor {x} outside qualified range {nodes[0]} to {nodes[-1]}")
    i = np.searchsorted(nodes,x,side="right").clip(1,len(nodes)-1)-1
    return i, (x-nodes[i])/(nodes[i+1]-nodes[i])


def decode_medium(model, optical, albedo):
    i,t = bracket(model["thickness"],optical)
    f = (1-t)*model["table"][i]+t*model["table"][i+1]
    banks = []
    for x in albedo:
        j,u = bracket(model["albedo"],x)
        banks.append((1-u)*f[...,j]+u*f[...,j+1])
    return np.stack(banks,-1)


def fit_medium():
    start = time.perf_counter()
    s = P["medium"]
    inc = np.linspace(.01,1,s["incidence"])
    d, a = np.asarray(s["thickness"]), np.asarray(s["albedo"])
    out = []
    for i, optical in enumerate(d):
        out.append(medium_histogram(optical,a,inc,s["paths_per_incidence"],P["training_seed"]+100+i))
        print("medium descriptor", optical, flush=True)
    model = dict(table=np.stack(out), thickness=d, albedo=a, incidence=inc)
    ck = save("medium", **model)
    radius = json.loads((HERE.parent/"ecro86/protocol/ecro86.json").read_text())["fixture"]["sphere"]["radius"]
    cases = [(radius*12., [.92,.80,.65]), (1.9,[.48,.71,.85]), (5.3,[.54,.76,.90])]
    scores = []
    for j,(x,rho) in enumerate(cases):
        halves = [medium_histogram(x,rho,inc,s["paths_per_incidence"],P["held_seed"]+j*3+k) for k in range(2)]
        fit = decode_medium(model,x,rho)
        y = .5*(halves[0]+halves[1])
        energy = y.sum(axis=(1,2))
        diff = float(np.sum((fit-halves[0])*(fit-halves[1]))/np.sum(y*y))
        # Chart-bin errors describe joint spatial/angular scattering, excluding the exact ballistic atom.
        scores.append(dict(optical=float(x), albedo=rho, raw_l2=float(np.linalg.norm(fit-y)/np.linalg.norm(y)),
                           split_noise=float(np.linalg.norm(halves[0]-halves[1])/(2*np.linalg.norm(y))),
                           debiased_l2=float(np.sqrt(max(diff,0))), signed_debiased_sq=diff,
                           max_channel_energy_error=float(np.max(np.abs(fit.sum(axis=(1,2))-energy))),
                           reference_mass=energy.tolist(), learned_mass=fit.sum(axis=(1,2)).tolist()))
    record("medium_fit", dict(checkpoint=ck, seconds=time.perf_counter()-start,
                              learned_coefficients=int(model["table"].size), held=scores))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("scope", choices=("coat","surface","medium"))
    args = cli.parse_args()
    RAW.mkdir(parents=True,exist_ok=True)
    {"coat":fit_coat,"surface":fit_surface,"medium":fit_medium}[args.scope]()
