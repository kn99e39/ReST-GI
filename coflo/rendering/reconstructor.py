"""The Reconstructor: an image of few samples without its noise, by a filter that a small network draws for every pixel.

An option after the readout, off by default (FirstHitRenderer.image, ``reconstructor``): no state and no transport depends on it. It is the reconstruction of the denoising track (worklog 118A, its mode U) for the
first-hit camera. What it filters are the two parts of the image, each by weights of its own:

  low    what the camera owns: the emitters that it sees and the light that comes straight from them (EMIT + L1), noisy where something hides the sun in part and at the edges of things
  high   what it reads from the state (H), noisy at edges and textures alone

What the network is told of a pixel are 24 numbers (kernel ``tell``): the logarithms of the two, the mean normal, distance and albedo of the first hits, the spread of the albedo, the number of samples, and how the pixel
hangs together with those around it: the share of pairs of samples, one from each, that lie on the same shape (nine numbers; which shape it is, is not told). All of it comes from the rays of the image itself. The filter
is three passes over 5 x 5 pixels, 1, 2 and 4 pixels apart, with weights that are not negative and sum to one: it moves light between pixels and makes none.

Three networks:

  full    that of the denoising track, 216,214 parameters: its first and its last layers see every pixel
  folded  2 x 2 pixels are one place with four times the numbers for all layers of the network; its last layer gives every pixel its 32 numbers back
  light   as folded, without the two layers of 3 x 3 places that look at the finest level once more

The weights of a network belong to a scene: none that was trained on one scene has done on another (worklog 115 of the denoising track). They come from a file.

The weights of the filter are made in the kernel that filters, from the 32 numbers a pixel that the network ends with (``filtered``). To write them down, 150 a pixel, took half of the network's time. The last layer,
which makes them, is part of that kernel's text: the kernel is compiled for a network when it is loaded (some tenths of a second, then kept on disk).
"""

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..physical.cuda_kernel import Program

TOLD, SIDE, INNER = 24, 5, 32                               # as in reconstructor.cu
STEPS = 1, 2, 4                                             # .. where the passes are numbered
WIDTHS = 16, 32, 48, 64


def _conv(a, b, size=3, stride=1):
    return nn.Conv2d(a, b, size, stride=stride, padding=size // 2)


def folded(x, fold):
    """[B, C, H, W] -> [B, fold^2 C, H / fold, W / fold]: the pixels of a block behind each other, row by row (the order of the kernels)."""
    B, C, H, W = x.shape
    return x.view(B, C, H // fold, fold, W // fold, fold).permute(0, 3, 5, 1, 2, 4).reshape(B, fold * fold * C, H // fold, W // fold)


def unfolded(x, fold):
    B, C, H, W = x.shape
    return x.view(B, fold, fold, C // fold ** 2, H, W).permute(0, 3, 4, 1, 5, 2).reshape(B, C // fold ** 2, H * fold, W * fold)


class Network(nn.Module):
    """kind: "full", "folded" or "light" (see the module text). inner(x): what the filter's weights are linear functions of, [B, fold^2 INNER, H / fold, W / fold]; x [B, TOLD, H, W] is told folded."""

    def __init__(self, kind="full"):
        super().__init__()
        c0, c1, c2, c3 = WIDTHS
        self.kind, self.fold = kind, dict(full=1, folded=2, light=2)[kind]
        if kind == "full":
            self.stem, self.d1 = _conv(TOLD, c0), _conv(c0, c1, stride=2)
            self.fuse = nn.Sequential(_conv(c1 + c0, INNER), nn.ReLU(), _conv(INNER, INNER))
        else:
            self.stem = _conv(4 * TOLD, c1)
            self.fuse = nn.Sequential(_conv(2 * c1, 2 * c1), nn.ReLU(), _conv(2 * c1, 4 * INNER, 1)) if kind == "folded" else _conv(c2, 4 * INNER, 1)
        if kind != "light":
            self.e1 = _conv(c1, c1)
        self.d2, self.e2, self.d3, self.e3 = _conv(c1, c2, stride=2), _conv(c2, c2), _conv(c2, c3, stride=2), _conv(c3, c3)
        self.u2, self.u1 = _conv(c3 + c2, c2), _conv(c2 + c1, c2 if kind == "light" else c1)
        self.head = _conv(INNER, len(STEPS) * 2 * SIDE ** 2, 1)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=1e-3)

    def inner(self, x, bent=None, joined=None):
        """bent(layer, x): a convolution and its ReLU; joined(low, x): the coarser level brought to the places of x, and x behind it. Default: by torch's operations."""
        r = bent or (lambda layer, x: Fn.relu(layer(x)))
        j = joined or (lambda low, x: torch.cat([Fn.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False) if low.shape[-2:] != x.shape[-2:] else low, x], 1))
        first = r(self.stem, x)
        s1 = first if self.kind == "light" else r(self.e1, r(self.d1, first) if self.kind == "full" else first)
        s2 = r(self.e2, r(self.d2, s1))
        u = r(self.e3, r(self.d3, s2))
        u = r(self.u2, j(u, s2))
        u = r(self.u1, j(u, s1))
        if self.kind == "light":
            return r(self.fuse, u)
        return r(self.fuse[2], r(self.fuse[0], j(u, first)))

    def forward(self, x):
        """The logarithms of the filter's weights, [B, 3 passes x 2 lights x 25, H, W], from x [B, TOLD, H, W]."""
        return self.head(unfolded(self.inner(folded(x, self.fold)), self.fold))


def filter_by(low, high, weights):
    """The filter on tensors (the reference of the kernel, and for training): low, high [B, 3, H, W], weights as Network.forward gives them."""
    B, _, H, W = low.shape
    lights = [low, high]
    for w, step in zip(weights.float().view(B, len(STEPS), 2, SIDE ** 2, H, W).unbind(1), STEPS):
        reach = step * (SIDE // 2)
        around = [Fn.unfold(Fn.pad(x, (reach,) * 4, mode="reflect"), SIDE, dilation=step).view(B, 3, SIDE ** 2, H, W) for x in lights]
        lights = [(x * torch.softmax(w[:, k], 1)[:, None]).sum(2) for k, x in enumerate(around)]
    return lights


class Reconstructor:
    """network: a Network, or the file of one (save()). It works on images of any even size."""

    def __init__(self, network, device="cuda"):
        if not isinstance(network, nn.Module):
            kept = torch.load(network, map_location="cpu", weights_only=True)
            network, state = Network(kept["kind"]), kept["state"]
            network.load_state_dict(state)
        self.network, self.fold = network.to(device).half().eval().to(memory_format=torch.channels_last), network.fold
        text = lambda x: "{" + ",".join(map(text, x)) + "}" if isinstance(x, list) else f"{x:.9e}f"
        in_twos = lambda x: text((x.detach().double().cpu() / math.log(2)).view(len(STEPS), 2 * SIDE ** 2, *x.shape[1:2]).tolist())          # (the kernel's exponential is that to the base 2)
        self.program = Program(Path(__file__).with_suffix(".cu"), WEIGHT=in_twos(network.head.weight), BIAS=in_twos(network.head.bias))

    @staticmethod
    def save(network, path, **more):
        torch.save(dict(kind=network.kind, state={k: v.detach().cpu().float() for k, v in network.state_dict().items()}, **more), path)

    def tell(self, emit, direct, state, shots, spp, size, fold=None):
        """(what the network is told, the two lights [pixels, 8]) of an image, both in half precision: its parts [pixels, 3] (float64), shots: the first hits of its rays (KernelCamera.shots); size: (width, height)."""
        (W, H), fold = size, self.fold if fold is None else fold
        if W % fold or H % fold:
            raise ValueError("a folded network needs an image of even width and height")
        told = torch.empty((H // fold, W // fold, fold * fold * TOLD), dtype=torch.float16, device=emit.device)
        light = torch.empty((W * H, 8), dtype=torch.float16, device=emit.device)
        run = self.program
        run.tell(W * H, run.struct("Shots", key=shots["key"], shade=shots["shade"], spp=spp, width=W, height=H), emit, direct, state, fold, told, light)
        return told, light

    @staticmethod
    def _bent(layer, x):
        """The convolution and the ReLU by one call of cuDNN: half of the time of the two."""
        return torch.cudnn_convolution_relu(x, layer.weight, layer.bias, layer.stride, layer.padding, layer.dilation, layer.groups)

    def _joined(self, low, x):
        (_, a, h, w), (_, b, H, W) = low.shape, x.shape
        out = torch.empty((1, a + b, H, W), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
        plain = lambda t: t.permute(0, 2, 3, 1)                         # (contiguous: the numbers of a place lie together)
        self.program.joined(H * W, W, H, w, h, a, b, plain(low), plain(x), plain(out))
        return out

    @torch.no_grad()
    def __call__(self, emit, direct, state, shots, spp, size):
        """The image [pixels, 3] (float64) from its parts; arguments as tell()'s."""
        (W, H), (told, light) = size, self.tell(emit, direct, state, shots, spp, size)
        inner = self.network.inner(told[None].permute(0, 3, 1, 2), self._bent, self._joined).permute(0, 2, 3, 1).contiguous()
        image, last = torch.empty_like(emit), len(STEPS) - 1
        for k in range(len(STEPS)):
            out = torch.empty_like(light) if k < last else None
            self.program.filtered(W * H, W, H, k, self.fold, inner, light, out, None if k < last else image)
            light = out
        return image
