# WL135 — GPU-native optical execution compilation

## Prospective baseline

WL135 is available in the repository. The retained comparison is WL134C BD at `df579225`. Each independent camera estimator keeps its RNG stream, first-hit rule, depth and output ownership. The mixed historical schedule uses native room 64 spp, OPT1 16 spp, OPT2 256 requested samples per pixel and 32 domain-first camera spp at 512 × 512. OPT2 launches independent primary and continuation pairs in OPT1-sized groups. The additional schedules are historical with 1 camera spp and uniformly configured 1 and 4 spp. These schedules characterize sampling cost. Execution speedup comparisons will be made within a schedule.

The frozen C2 checkpoint, original room, optical domains, receiver maps, and all forward and integration contracts remain the source for camera comparisons. Prior evidence motivates compilation across multiple connected optical operations. The exact intervention and comparison protocol will follow the baseline and operation audit. Prior artifacts and WL132 integration work are retained.

## Stage A and B — baseline and target selection

All four points use the same 512 × 512 camera pose, learned checkpoint, same-scene maps and timer boundary. Times are warm medians in milliseconds. The native split and room-first optical columns are separate synchronized measurements. CPU output and combined-pass frame overhead prevent subtracting these independent medians from whole-frame samples to estimate an exact residual.

| Native / OPT1 / OPT2 / domain-first spp | Domain-first camera | Complete frame | Native split | Room-first optical | Optical exits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 / 16 / 256 / 32 | 1,025.3 | 2,983.8 | 687.3 | 1,190.2 | 3,004,077 |
| 64 / 16 / 256 / 1 | 348.2 | 2,295.7 | 685.6 | 1,188.1 | 93,672 |
| 1 / 1 / 1 / 1 | 350.3 | 570.4 | 129.0 | 12.4 | 93,672 |
| 4 / 4 / 4 / 4 | 383.9 | 614.9 | 133.4 | 21.0 | 374,784 |

For uniform 1 spp each pass traces 262,144 primary rays with its own seed. OPT2 separately prepares and queries 262,144 second rays, then admits the same room-hit pair predicate. Native NEE and BSDF rays still iterate under the original depth bound. At the historical settings native primary rays number 16,777,216, OPT1 primary rays 4,194,304, OPT2 primary/second queries 67,108,864 each and domain-first primary rays 8,388,608. First-hit classes determine the contributions. None of these budget differences is an execution speedup.

The WL134C 1-spp BD source capture attributes roughly 4,030 CUDA kernels and 47.8 ms of host span to learned feature creation, 1,476 kernels and 33.8 ms to fixed-block network evaluation, and 3,776 kernels and 50.5 ms to boundary response. Approximately 119.5 MB of recorded copy traffic is attached to host materialization of camera output arrays, which the frame comparison consumes. The Dr.Jit exterior walk has both original traversal and staging and remains distinct. Its modern zero-copy interface was unavailable in the retained Dr.Jit 0.4.6 environment and the earlier legacy attempt failed. Wholesale framework migration and CUDA Graph replay across host-dependent geometry are outside this candidate.

## Stage C — execution compilation design freeze

Schedule the smooth path from the existing domain intersection and normal interface, using the original physical Fresnel importance and Beer attenuation. The geometry and population at order k depend on earlier geometry, not on the deterministic learned branch weights. Store the ordered position, outgoing direction, affected sample ID, distance, absorption and response incidence. Preserve forward and reciprocal incidences, including zero TIR transmissions. Evaluate the frozen operator in tiles across orders with the same 4,096-row network GEMM shapes. Then use a per-lane CUDA event queue to replay throughput across every admitted order. The Torch replay ablation T isolates the combined tape and changed response dispatch from the native replay G. G builds the queue using exact sample and order indices and performs FP64 multiplication without fused multiply-add. The compiled queue does not perform allocation for additional paths or change the immutable transport representation.

The tape and queue are per camera chunk. A CUDA module persists per process/device, while no position, response, lane or address is reused between poses or after an edit. Existing receiver maps and the Dr.Jit walk remain consumed by the original continuation. Rough materials and unsupported response operators use the retained branch. The underlying geometry remains in the original Torch backend, including shape-specific geometry methods already present in the baseline. The same scheduling and replay code invokes sphere, moved geometry, absorptive prism and curved lens semantics through its domain interface. The four initial compact smoke scenes exercised matched unchanged outputs, and the prism control included 2,763 TIR interactions at V0. Primary and held comparisons are frozen by the comparison artifact.
