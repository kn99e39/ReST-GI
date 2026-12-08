# WL118F Amendment 1

The tier-0 sharp worker stopped in scene setup because the inherited WL118E fixture loader passed a Mitsuba analytic rectangle to the ECRO adapter, which requires triangle positions and indices. No sharp queries, tables or conditional evidence existed at this point. The runner now supplies two triangles per rectangle using the original center, signed axes, half extents and winding. Shape identity, GGX alpha, RGB intensities, views, hierarchy, budgets and gate are preserved. The entry point also masks missed-ray shape sentinels before indexing the region map.

The BMW27 and LR3 tier-0 outputs from the original run remain in place. Only the missing sharp worker is replayed at tier 0 with the original seeds. Both commands and their output provenance are recorded with the final evidence.
