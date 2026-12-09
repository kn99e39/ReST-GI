# WL118I execution amendment 1

The first basis preflight stopped before any transport replicas. Summing the normalized float32 spatial weights produced a one-ULP difference of 1.1920929e-7 against the 1e-7 preflight tolerance. Evaluate the frozen Gaussian weights in float64 using the identical float32 persisted layout. The original verification tolerance, geometry, coefficient budget and physical acceptance gates remain in force. The failed preflight log is preserved.
