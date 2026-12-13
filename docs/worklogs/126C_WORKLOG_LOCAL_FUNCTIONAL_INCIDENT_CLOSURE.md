# WL126C — Local Functional Incident Closure

## 2026-12-11 KST · Owner-authorized Stage B' and Stage C closeout

WL126C continues WL126B only to test whether a localized functional incident state can preserve physical directional receiver action.

The historical WL126B 16-D and 256-D incident results remain preserved. WL126B's native relation STOP is unchanged.

### Stage B' physical qualification

One candidate was frozen:

- incident representation: `A4_local441`;
- 441 coefficients per native bin;
- 28,224 coefficients per patch/channel;
- 112,896 FP32 bytes per patch/channel;
- dense native-semantics coupling only;
- no relation-ray, patch, visibility or global-tail changes.

Mandatory arms were P0 physical direct, P1 scalar64 dense, P2 incident16 dense, P3 incident256 dense and P4 local441 dense.

Synthetic and real held results passed the prospective field and receiver-action gates:

| Synthetic case | P3 incident256 L1 | P4 local441 L1 |
|---|---:|---:|
| shifted | 0.9985 | 0.2540 |
| narrow | 3.5829 | 1.4721 |
| correlated | 0.7823 | 0.3526 |

Real stress field reconstruction also passed every N5/N7/E2 fixture:

| Case | P3 field L1 | P4 field L1 |
|---|---:|---:|
| N5 | 1.5482 | 0.9616 |
| N7 | 1.1298 | 0.8851 |
| E2 T0 | 3.3635 | 1.2361 |
| E2 T1 | 2.9652 | 1.1943 |

The worklog's real table is recorded without manual estimates; exact values are in `incident126C.json`.

In the real stress cohorts P4 passed the positive field gate and the narrow-lobe action gate in all four fixtures, and P4 negative fraction did not increase beyond P3.

Stage B' therefore passed and entered Stage C.

### Stage C learned sender/receiver

The Stage C trial used matched synthetic source-distinguishable fields, a learned P4 local sender/receiver, scalar64, rank16 and rank256 controls, and two seeds.

The source family was corrected to keep native bin means constant while changing spatial-angular field structure. It was evaluated against the same candidate local coefficient contract.

Held results:

| Seed | Scalar | Rank16 | Rank256 | Joint P4 |
|---|---:|---:|---:|---:|
| 126301 | 0.02685 | 0.03338 | 0.08610 | 0.13473 |
| 126302 | 0.02288 | 0.02270 | 0.12119 | 0.14834 |

Joint P4 coefficient L1 was 0.3148 / 0.3107.

The two-seed gate failed:

- joint P4 action was not at least 10% better than rank16;
- held target range was 0.0259 / 0.0251, below the predeclared 0.10 source-distinguishable range;
- scalar/rank16 controls remained better in held action.

### Verdict

WL126C result:

- localized incident physical field qualification: PASS;
- physical receiver action: PASS for the tested synthetic and real stress controls;
- learned functional sender/receiver: STOP at learned H2 information/operator limit;
- Stage D integrated HIGH: NOT RUN;
- Stage E geometry-edit reuse: NOT RUN.

This is a valid bounded Stage C negative. It does not falsify every possible functional local operator, and it does not authorize another candidate or capacity search. The P4 representation is not adopted.

No learned Stage C result is used to claim integrated HIGH, geometry-edit reuse or production economics.
