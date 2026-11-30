| quantity | value |
|---|---|
| Q | 66144 |
| K | 32 |
| QK | 2116608 |
| hits | 1171903 |
| hit_fraction | 0.5536703064525883 |
| proxy_rna_queries | 18750448 |
| shadow_rays_for_proxy | 18750448 |
| dynamic_state_bytes | 8466432 |
| raw_descriptor_bytes | 194727936 |
| note | stages run in separate processes (Mitsuba on Windows, torch in WSL) and are summed; one-hop RNA evaluation at the hits, no path tracing |
| latency probe_rays_gpu_wl28 | 5.79 ms |
| latency remote_light_sampling | 1288.37 ms |
| latency proxy_rna_evaluation_gpu | 1844.63 ms |
| latency persistent_feature_lookup_wl28 | 3.46 ms |
| latency encoder_aggregation | 13.29 ms |
| latency decoder | 0.46 ms |
| latency dynamic_state_update_total | 3155.54 ms |
| latency frozen_rna_roi_render_gpu | 106.00 ms |
