
"""Offline positive projections against actual or physically qualified matrices."""
import torch

from block125a import CAP, NTEMPL, Parameters, basis, permute_native


def solve(design,target,iterations):
    """Batched projected FISTA for small nonnegative solves."""
    g=design.transpose(-2,-1)@design
    h=design.transpose(-2,-1)@target
    lip=g.abs().sum(-1).amax(-1).clamp_min(1e-12)
    g=g/lip[...,None,None]
    h=h/lip[...,None,None]
    old=torch.zeros_like(h)
    x=old
    t=1.
    for _ in range(iterations):
        nxt=(x-g@x+h).clamp_min(0)
        a=.5*(1+(1+4*t*t)**.5)
        x=nxt+(t-1)/a*(nxt-old)
        old=nxt
        t=a
    return old


@torch.no_grad()
def fit(m,mode,bank,iterations=120,shortlist=5):
    target=permute_native(m).flatten(0,1)
    original=torch.arange(len(target),device=m.device)%256
    bas,smooth=basis(mode,m.device,m.dtype)
    selectors=[]
    coeffs=[]
    for q,ix in zip(target.split(4096),original.split(4096)):
        if mode=="smooth7":
            a=torch.cat((bas,smooth[:,None]),1).expand(len(q),-1,-1)
            sel=torch.zeros(len(q),device=q.device,dtype=torch.uint8)
            coef=solve(a,q,iterations)
        else:
            b=bas.expand(len(q),-1,-1)
            active=bank[ix].to(m.dtype)
            initial=solve(b,q,iterations//2)
            r=q-b@initial
            score=(active@r).clamp_min(0).square().sum(-1)/active.square().sum(-1).clamp_min(1)
            chosen=score.topk(shortlist,dim=1).indices
            rows=torch.arange(len(q),device=q.device)[:,None]
            a=torch.cat((b[:,None].expand(-1,shortlist,-1,-1),active[rows,chosen][...,None]),-1)
            v=solve(a,q[:,None],iterations)
            err=(a@v-q[:,None]).square().sum((-1,-2))
            best=err.argmin(1)
            rr=rows[:,0]
            sel=chosen[rr,best].to(torch.uint8)
            coef=v[rr,best]
        selectors.append(sel)
        coeffs.append(coef.transpose(1,2))
    return Parameters(torch.cat(coeffs).reshape(-1,256,3,CAP[mode]).contiguous(),
                      torch.cat(selectors).reshape(-1,256).contiguous(),mode)


@torch.no_grad()
def nonnegative_factor(m,r,steps=160):
    """Matched storage control with its own independently optimized factors."""
    x=m.permute(0,3,1,2)
    rnd=torch.Generator(device=m.device).manual_seed(125800+r)
    n,c,k,_=x.shape
    scale=x.mean((-1,-2),keepdim=True).clamp_min(1e-8).sqrt()/r**.5
    a=(.5+torch.rand((n,c,k,r),device=m.device,generator=rnd))*scale
    v=(.5+torch.rand((n,c,r,k),device=m.device,generator=rnd))*scale
    for _ in range(steps):
        t=a.transpose(-1,-2)
        v*=((t@x)/((t@a)@v).clamp_min(1e-15))
        t=v.transpose(-1,-2)
        a*=((x@t)/(a@(v@t)).clamp_min(1e-15))
    return (a@v).permute(0,2,3,1)


def rel_l1(v,w):
    return float((v-w).abs().sum()/w.abs().sum().clamp_min(1e-17))


def matrix_metrics(pred,m,src):
    t=m.mean(-1)
    p=pred.mean(-1)
    eps=(pred-m).abs()
    weight=t>t.amax(1,keepdim=True)*.03
    angles=pred.sum(1)
    exact=m.sum(1)
    direct=pred.amax(1)
    td=m.amax(1)
    mask=td>td.mean()*0.02
    pa=torch.einsum("noic,lnic->lnoc",pred,src)
    ta=torch.einsum("noic,lnic->lnoc",m,src)
    hist=(p.argmax(1)==t.argmax(1))&(t.amax(1)>t.mean()*.02)
    return dict(l1=rel_l1(pred,m),frobenius=float(eps.norm()/m.norm().clamp_min(1e-17)),
        entry_p95_absolute=float(torch.quantile(eps.flatten(),.95)),
        energetic_entry_l1=rel_l1(pred[weight],m[weight]),
        one_hot_relative_median=float(torch.median(eps.sum((1,3))/m.sum((1,3)).clamp_min(1e-17))),
        one_hot_worst=float((eps.sum((1,3))/m.sum((1,3)).clamp_min(1e-17)).max()),
        angular_peak_absolute_match_fraction=float(hist.sum()/((t.amax(1)>t.mean()*.02).sum().clamp_min(1))),
        angular_peak_value_l1=rel_l1(direct[mask],td[mask]),integrated_response_l1=rel_l1(angles,exact),
        action_l1=[rel_l1(a,b) for a,b in zip(pa,ta)])
