"""train.py views_folder out.pt kind steps: the Reconstructor of the Spaceship: experiments/coflo155/train_reconstructor.py on the views of views.py, whose images have 4 (twice) and 8 samples, told sample
by sample. COFLO155_SECONDS: how long a run may take; it goes on from out.pt.part."""
import functools, sys
from pathlib import Path
import torch
torch.cuda.set_per_process_memory_fraction(.75)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coflo155"))
import train_reconstructor as T                                         # noqa: E402


class Views(T.Views):
    def __init__(self, folder, held_out=False):
        super().__init__(folder, held_out)
        self.spps = tuple(sorted(k[5:] for k in self.rows[0] if k.startswith("told_")))
        T.Network = functools.partial(NETWORK, told=self.rows[0]["told_" + self.spps[0]].shape[-1])

    def batch(self, rng, n=T.BATCH, crop=T.CROP):
        return super().batch(rng, n, crop)


HELD = 20.


def loss_of(net, told, light, clean):
    """As T.loss_of, whose logarithm has no value for light below -1: since worklog 158 the camera takes away what moving shapes hide of the sky, and a pixel of few samples can come out that low.
    HELD: beside it the logarithms of the filter's weights are held to about that size. The images that the network gets are nearly right already (40 dB in the Dining Room), so the quickest way down is to copy the pixel: by step 70 the
    logarithms were at 13,000, the weights were 0 and 1, no gradient came through any more, and the loss stayed at .009 for good."""
    with torch.autocast("cuda", dtype=torch.float16):
        weights = net(told)
    low, high = T.filter_by(light[:, :3], light[:, 3:], weights)
    a, b, log = clean[:, :3], clean[:, 3:], lambda x: torch.sign(x) * torch.log1p(x.abs())
    return 20 * (T.shown(low + high) - T.shown(a + b)).square().mean() + .05 * ((log(low) - log(a)).abs().mean() + (log(high) - log(b)).abs().mean()) + (1e-3 * torch.relu(weights.float().abs() - HELD).mean() if torch.is_grad_enabled() else 0), low + high


T.Views, T.loss_of, NETWORK = Views, loss_of, T.Network
if __name__ == "__main__":
    T.main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
