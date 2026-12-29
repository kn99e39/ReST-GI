"""train.py views_folder out.pt kind steps: the Reconstructor of the Spaceship: experiments/coflo155/train_reconstructor.py on the views of views.py, whose images have 4, 8 and 16 samples (a pixel's noise here asks for more samples than the
Dining Room's). COFLO155_SECONDS: how long a run may take; it goes on from out.pt.part."""
import sys
from pathlib import Path
import torch
torch.cuda.set_per_process_memory_fraction(.75)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coflo155"))
import train_reconstructor as T                                         # noqa: E402


class Views(T.Views):
    def __init__(self, folder, held_out=False):
        super().__init__(folder, held_out)
        self.spps = tuple(sorted(int(k[5:]) for k in self.rows[0] if k.startswith("told_")))

    def batch(self, rng, n=T.BATCH, crop=T.CROP):
        return super().batch(rng, n, crop)


T.Views = Views
if __name__ == "__main__":
    T.main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
