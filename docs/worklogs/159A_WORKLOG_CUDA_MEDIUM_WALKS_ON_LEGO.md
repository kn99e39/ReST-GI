# 159A — CUDA medium walks on LEGO

2027-01-01, RTX 5080, Windows CUDA. The owner asked to connect the SSS fast path
and render LEGO. This run uses the same frozen carrier in both arms, with 8,693
patches including 2,601 yellow medium patches. The current code still supports
this kept carrier. The run isolates the new SSS response from changes to the
partition, including the partition without the mesh-edge exceptions in WL141B.

The working tree was based on `05d20422`. The CUDA walk, atlas entry sampler,
and physical regression came from `d2c2da6a`. The LEGO runner in
`experiments/coflo159/fast_lego.py` fits 67,108,864 walks with seed 7 at the rest
pose, compiles the resulting node kernel and uses its matrices in the current
first-hit renderer. The baseline uses the compiled response kept under
`results/lego/kept`. Both use the same glass responses, two-order transport
and delta chains, without a Global generator or reconstruction. The fast fit
and its initial render succeeded in the first run. Timing hit the process's
11.94 GiB Torch limit when the fitted node kernel stayed resident alongside its
compiled matrices. The final run released that fit after compilation, as in
the kept path, and finished at the same memory limit.

Quality uses the three existing Mitsuba volpathmis references
`reference_lego_{0,16,32}.npz` from `C:/Projects/NRC_Scenes/Scenes/runs`.
Each 512 × 512 render averages eight 4-spp images with seeds 50 to 57.
PSNR uses clipped sRGB, on pixels whose linear reference sum exceeds `1e-6`.
Finished-frame timing uses 4 spp and seed 50, with a lead-in from the previous
pose for each of frames 12 to 23. The timer includes the pose edit, update,
camera and GPU synchronization. Each arm ran once in a separate process on the
same device.

| Response | Frame 0 | Frame 16 | Frame 32 | Mean PSNR | Median frame time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kept | 20.076 dB | 20.195 dB | 20.108 dB | 20.126 dB | 65.84 ms |
| CUDA fit | 20.149 dB | 20.273 dB | 20.186 dB | 20.203 dB | 66.41 ms |

The CUDA walk and node fit took 8.45 s. The next step compiled the node kernel
into the response that the renderer consumes. The comparable legacy build time
was not measured in this run. The gain being tested is in response preparation.
This pair establishes neither a runtime speedup nor a quality improvement over
independent fits. The two arms give 27.01 and 27.09 dB on the full frame,
including the black background.

All six tests in `tests/test_coflo_medium_first_hit.py` passed. The walk test
compares throughput and flux-weighted exit position and direction against the
Mitsuba walk on a scattering body with a diffuse object inside. It also checks
the atlas entry patch, bin and coordinate distributions.

Review renders, full timing rows, checkpoint and carrier hashes are indexed in
[`evaluation/159A/manifest.json`](../../evaluation/159A/manifest.json).
Raw weights and linear images are kept at `results/lego/sss_fast/{fast_ab,kept_ab}`.

Addendum, 2027-01-02: the pictures, PSNR and frame times above are of a partition
that had been given up (worklog 141B). [Worklog 159B](159B_WORKLOG_LEGO_ON_THE_PARTITION_IN_FORCE.md)
has them on the partition in force.
