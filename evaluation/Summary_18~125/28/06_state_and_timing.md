| quantity | value |
|---|---|
| Q_queries | 66144 |
| K | 32 |
| QK_probes | 2116608 |
| probe_hit_fraction | 0.5536703064525883 |
| probe_hits_by_part | {'plate': 608972, 'teapot2': 483311, 'teapot3': 22014, 'teapot4': 57606} |
| state_dim | 32 |
| state_bytes_float32 | 8466432 |
| raw_descriptor_bytes_float32 | 169328640 |
| params | {'relational': 33187, 'local_only': 33763} |
| structure | O(Q*K) probe rays and per-probe encoder work for fixed K; no all-pairs interaction |
| latency_note | stages run in two processes (Mitsuba on Windows, torch in WSL) and are summed; the remote-feature figure is RNA's triplane module alone on GPU-resident positions (checked identical to the hooked features); frozen RNA rendering and its G-buffer are not included |
| latency probe_rays_gpu | 5.79 ms |
| latency remote_feature_lookup | 3.46 ms |
| latency remote_feature_lookup_via_full_rna_forward | 116.71 ms |
| latency remote_feature_lookup_incl_host_copies | 153.95 ms |
| latency state_encoder_aggregation | 6.43 ms |
| latency decoder | 0.26 ms |
| latency local_only_total | 0.64 ms |
| latency relational_update_total | 15.67 ms |
| latency relational_update_plus_inference | 15.93 ms |
