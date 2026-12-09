# WL118G Amendment 2

Partition the BMW27 replica index across four processes to reduce elapsed time on the same device. Use the existing per-replica checkpoint names and immutable A0 address bank. Completed files are skipped by the original checkpoint rule. No replica, path, random seed, precision threshold or hypothesis changes. This is an execution-only schedule change.
