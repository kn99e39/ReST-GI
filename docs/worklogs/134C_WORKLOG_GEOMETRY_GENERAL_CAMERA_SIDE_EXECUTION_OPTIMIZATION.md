# Worklog 134C — Geometry-general camera-side execution optimization

## Prospective scope

The camera execution experiment begins from the retained WL133A smooth-response reuse on `ecro_lr3_adapter`. WL134B's forward evidence stays separate. The [measurement protocol](../../experiments/ecro_cam134c/protocol.json) fixes the retained maps, geometry, seed, frame interpretation and sampling. The 1/4/8/16/32 sweep changes only domain-first excursion spp. Native room 64 spp and receiver-map room-first 16/256 spp remain at the original complete-frame operating point.

## Runtime boundary and C correction

The retained continuation builds FP32 OptiX rays in Torch, stages origins and directions through NumPy, executes the Dr.Jit native random walk, then copies estimator radiance and first-hit classes back into Torch. The original 0.1 mm ray offset and native traversal work are preserved. On Dr.Jit 0.4.6 the modern `__dlpack_device__` export was unavailable. A separate legacy-export probe aborted in native reference-release code on the installed Windows stack. Its log and the failed initial C screen are preserved. The corrected C candidate packs the FP32 ray components into one owned host array, retains the native traversal and random stream, and stages packed FP32 radiance and int32 classifications. The original FP64 radiance accumulation resumes on the Torch device. Copies and their synchronization remain explicit. This route requires no cross-runtime shared-device lifetime assumption.
