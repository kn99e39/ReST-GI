# Worklog — Unified ECRO Framework Integration (2026-12-14)

Batch WL132 (regular). The owner's briefs:
- "ReST-GI — WL132 (provisional), Unified ECRO Framework Integration: Native ECRO + H2 Functional Transport + Medium-aware
  Optical Transport";
- "WL132 — Amendment 1, Reconstruction & Denoising Integration Scope Clarification".

Both were pasted on 2026-12-14. The amendment arrived before any protocol freeze. Its requirements are therefore part of the
primary protocol and are not a post-freeze amendment.

This worklog is append-only. The architecture and the candidate inventory are in
`docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md`. The full Stage A audit is in
`docs/plans/wl132_integration/CANDIDATE_INVENTORY_FULL.md`.

## 1. Stage A: integration audit (2026-12-14)

### 1.1 Revision and concurrent-work audit
- `ecro_lr3_adapter` HEAD e6ede631 (WL130A close-out). Working tree clean. Equal to `origin/ecro_lr3_adapter`.
- The WL131 Amendment 1 commit (8a7c89e6) is an ancestor.
- Worktrees present and not touched:
  - `.claude/worktrees/{8dna-baseline, d01 (ecro_dielectric), wl53}`;
  - two codex worktrees.
- No WL132 file, protocol or experiment directory existed before this session.
- LabServer69: the WL131 Amendment 1 primary chain was running (`~/rest_gr131`, stage life_R1 at 16:21 KST), holding
  `/tmp/transgi_admit.lock`. WL132 does not use LabServer69 (§1.3).
- Local RTX 5080: idle at audit time.

### 1.2 Cross-session coordination
Two messages were sent at the session's own initiative, because the brief asks for both sessions to be consulted when they can be
reached. Replies were received from both. They are recorded as facts reported by those sessions, not as approvals.

- **WL131 session** (geometry-driven relations). It reported:
  - It does not own ECRO training. It has no record of an approved objective after WL127A.
  - No BMW27 training is running in that session.
  - B1-QP is `experiments/ecro_gr131/b1qp131.py` `CtxQP`, which overrides only `_lookup`. It is not adopted beyond WL131 and no
    interface plan is authorised.
  - The relation statement is `adapt131.relation_q(...) → hit, hbin, z, t, flags`.
  - It is actively changing `experiments/ecro_gr131/*`, its design doc, and appended hunks of the living documents.
- **H2/Dielectric session**. It reported:
  - WL126D, WL130 and WL130A are closed. Nothing is running. Its packages and raw results are read-only for WL132.
  - Reusable modules versus fixture-only modules: `response130`, `compose130`, `couple130`, `common130`; `camopt130a`,
    `walk130a`, `scene130a`; and the `opt128` core modules.
  - The WL130 C2 checkpoint hashes. Two of the four were re-verified locally: C2_SMOOTH_seed13001 a738031d…,
    C2_ROUGH_seed13001 b8076e21….
  - The 44 WL126D Stage C1 checkpoints. Their hash list was copied to
    `results/int132/provenance/wl126d_stageC1_checkpoint_sha256.txt`.
  - SYN/SYNL senders collapsed to zero.
  - The WL126D receiver is terminal-only.
  - Smooth LearnK equals physical Fresnel to ≤ 1e-4.
  - `learn126d` imports another session's uncommitted `ecro_dft126c` files read-only.

### 1.3 Owner decisions (2026-12-14, in this session)
1. Placement: local RTX 5080 only. BMW27 runs under WSL ext4.
2. LR3 H2 has three parts:
   - a minimal functional head extension of `model86`;
   - a within-patch geometric chart on the B0 patches, as an adapter;
   - new pointwise (x, ω) targets from the qualified probe estimator.
3. Mixed scene: the D01 room, with integrated H2 trained there and the existing WL130 convex dielectrics.

### 1.4 Candidate inventory
- A read-only workflow audited the repository. It ran 8 subsystem readers and 1 critic.
- It covered:
  - native ECRO;
  - BMW27 learnability;
  - H2;
  - optics;
  - camera / path accounting;
  - geometry;
  - reconstruction (Amendment 1);
  - environments.
- It found 128 candidate entries.
- Raw output: `results/int132/stageA/`.
- Generated inventory: `docs/plans/wl132_integration/CANDIDATE_INVENTORY_FULL.md`.
- The binding dispositions are in plan §2.

The audit's main findings that shape the design:
- **Terminology.** The native "Single Flight" (camera event 3) and the Q/P "Global" tail (camera events 4+) both lie inside
  HIGH. LOW (E1 + E2) is never learned. The brief's "Single Flight (LOW)" does not match the code.
- **No EMIT.** The native frame has no EMIT term.
- **Terminal receiver.** The WL126D receiver produces 21 terminal functionals. It has no outgoing state.
- **No mesh chart.** LR3 mesh patches have no continuous chart. The `(a, b)` arguments of `pt114a.patch_point` are sample-space
  coordinates.
- **Double counts in WL130A, confirmed in code:**
  - BOUNCE family R overlaps the native path "exterior reflection then NEE" (`tracer_d01.render_b` keeps reflected
    continuations and does NEE at the room vertex).
  - Rough FIX family R overlaps native NEE at the rough dielectric vertex.
  - The flux shares quoted by the audit were not re-measured.
- **No ownership rule at optical domains.** No rule existed for native relation rays or shadow rays that meet an optical
  domain.
- **XRI checkpoint binding.** Every XRI U/G/T/D checkpoint is sha-bound to CAR1 / CAR2 / VDEN_F_10202. R1 is a native
  scalar-table lookup.
- **E2 cohort tail.** The WL126D E2 cohort's native tail comes from a WL86 SUM checkpoint.
- **Stack split:**
  - XRI: Mitsuba 3.9.1 + triton-windows.
  - Optical / D01 / H2-historical: 3.5.1.
  - LR3: ≥ 3.6.4 locally.
  - BMW27: Linux only.

### 1.5 Architecture (Stage A design)
Recorded in plan §§3–10:
- state contract;
- ECRO-H2 head;
- chart;
- converters;
- loss adapter;
- relation backend boundary;
- the R0 ownership table and the domain-ownership rule;
- reconstruction mapping and R1′;
- stack / process layout;
- arms.

<!-- Later sections are appended below as the batch proceeds. -->
