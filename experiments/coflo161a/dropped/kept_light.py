"""What the links between things that stand bring of the light that is sent, kept from one build to the next.

A build couples twice what its patches send (coflo.transport.compose: q, and q + G). From a frame to the next most of it is what it was. Light adds up, so for the links between clusters of a relation (coflo.transport.cluster_relation)

    what arrives now  =  what the links that stand brought at the build before of what was sent then, with nothing in their way that moves          (kept)
                       + the same links with the difference of what is sent now                                                                     (of the patches that send otherwise)
                       - what the moving shapes take of these links now                                                                             (those links that they are in the way of)
                       + what the links bring that were made for the present poses                                                                  (from body to body)

and the last three are asked at every build. Nothing here is out of date: at every build the sum is what all links bring of what is sent at the present poses, up to rounding.

Which patches send otherwise. ``bound`` below 0: all whose radiance is not the same to the bit, for the light q, which is the same on every patch where the light of the sources is the same. G is a little different everywhere
as soon as anything moves. For the coupling that is looked at a patch therefore goes on with what it sent as long as no radiance of it is further off than ``bound``, compared with what it sent last, so that nothing adds up over
builds. What a point sees is a mean of what is sent towards it (the shares of all senders in its directions sum to one at most), and no response sends more than arrives, nor does the way of the camera to it add any. So no
pixel is further off than ``bound`` either. ``step_of(white)`` is the bound at which that cannot be told in the picture that is shown: half a step of its 8 bits where the curve of sRGB is steepest. It follows from the picture and
not from a scene, and no other number is in it.

Rounding. A sum that is kept and corrected at every build gathers the rounding of all corrections. So at every build a small part of it (one of PARTS) is made anew from what the patches have sent.
"""

import torch

STEPS, SLOPE = 255, 12.92                   # of the picture that is shown: steps of a colour, and how fast sRGB rises where it is steepest (in the dark)
PARTS = 64                                  # builds after which every kept sum has been made anew once


def step_of(white=1.):
    """The largest radiance that cannot move a pixel of the shown picture by half a step. white: the radiance that is shown as white."""
    return float(white) / (2 * STEPS * SLOPE)


class KeptLight:
    """The kept part of one coupling of a build, for a SplitCoupling (coflo.transport.coupling_kernel). It begins anew where the relation is another one or the shapes that stand are others."""

    def __init__(self, coupling, bound=-1.):
        self.coupling, self.bound = coupling, float(bound)
        self._of, self.builds = None, 0

    def _start(self, rel, C):
        """Nothing sent, nothing brought: the first difference is then all that is sent."""
        k, dev, P, N, D = self.coupling, rel.links.device, rel.P, rel.clusters.N, rel.clusters.T ** 2
        zeros = lambda *size: torch.zeros(size, dtype=torch.float32, device=dev)
        others = k._directed                                                    # the patches that send by direction
        row = torch.full((P,), -1, dtype=torch.int32, device=dev)
        row[others.long()] = torch.arange(len(others), dtype=torch.int32, device=dev)
        child = rel.clusters.given_to(k.program)._given["child"].view(-1, 2).long()
        up = torch.full((N,), -1, dtype=torch.int32, device=dev)
        inner = torch.nonzero(child[:, 0] >= 0)[:, 0]
        up[child[inner].reshape(-1)] = inner.to(torch.int32).repeat_interleave(2)
        self.held = dict(mean=zeros(P, 3), beam=zeros(len(others), D, 3), less=zeros(P, 3), beams_less=zeros(len(others), D, 3), shown=zeros(N, D, 3), change=zeros(N, D, 3), stood=zeros(P, D, 3), up=up, others=row)
        self.data = k.program.struct("Kept", marked=None, bound=self.bound, **self.held)
        # the parts that are made anew in turn: nodes, and receivers with the links that arrive at them (they lie receiver after receiver)
        to = rel.links[:rel.stood, 0].contiguous()
        self.nodes, self.receivers = ([n * j // PARTS for j in range(PARTS + 1)] for n in (N, P))
        self.links = torch.searchsorted(to, torch.tensor(self.receivers, dtype=torch.int32, device=dev)).tolist() if rel.stood else [0] * (PARTS + 1)
        self._of, self.builds = (rel, rel._stood_links, rel.clusters), 0

    def brings(self, rel, senders, C):
        """(the Links of the kernels with what arrives at every patch at the present poses, by direction). The coupling's data hold what is sent."""
        k = self.coupling
        run, D = k.program, rel.clusters.T ** 2
        if self._of is None or any(a is not b for a, b in zip(self._of, (rel, rel._stood_links, rel.clusters))):
            self._start(rel, C)
        others, N = k._directed, rel.clusters.N
        self.data.set(marked=torch.zeros(N, dtype=torch.bool, device=rel.links.device))
        run.differ(rel.P, k.data, self.data)
        run.differ_by_texel(len(others) * D, k.data, senders, C, self.data, others)
        run.rise_again(N * D, C, self.data)
        run.cross_again(rel.stood, C, self.data, rel.links)
        self._renew(rel, C)
        self.data.set(marked=None)
        arrives, stood = self.held["stood"].clone(), rel.stood
        given = dict(used=rel.used, sent=None, shown=self.held["shown"], arrives=arrives, light=arrives, clear=rel.clear, open=rel._open, bare=rel.bare, laid=rel.laid, NB=rel.NB)
        some, many, wide = rel.asked
        run.cross_less(wide, C, run.struct("Links", links=rel.links, **given), some, many)
        far = run.struct("Links", links=rel.links[stood:], **given)
        run.cross_over(rel.wide_links - stood, C, far)
        self.builds += 1
        return far

    def _renew(self, rel, C):
        """Makes a part of what is kept anew."""
        run, j, D = self.coupling.program, self.builds // 2 % PARTS, rel.clusters.T ** 2
        if self.builds % 2 == 0:
            a, b = self.nodes[j:j + 2]
            run.rise_anew((b - a) * D, C, self.data, a)
        else:
            (a, b), (first, last) = self.receivers[j:j + 2], self.links[j:j + 2]
            self.held["stood"][a:b] = 0
            run.cross_anew(last - first, C, self.data, rel.links, first)

    def nbytes(self):
        return 0 if self._of is None else sum(x.numel() * x.element_size() for x in self.held.values())
