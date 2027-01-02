# 1차 보고: Current Architecture Assessment와 Priority 1 후보 5개

**검토 기준:** branch `Canonical_CoFLO`, commit `1622738e`, working tree clean. 외부 기준 `7a20b6ff` 이후 `coflo/` 변경은 없습니다. 이번 작업에서 실행·수정·commit한 것은 없습니다.

**방법:** 읽기 전용 agent 9개가 C01~C19를 code와 worklog 원문에 대조했습니다. 저는 `generator.py`, `kept_factors.py`, `split_states.worth`, `first_hit._take_sky`/`_update`, `standing_light.py`, `compose.coflo_total`, WL149A를 직접 읽어 Priority 1 판단과 맞춰 보았습니다.

**한계:** 수치는 모두 worklog나 plan 문서의 과거 측정입니다. `results/` 아래 raw data는 대부분 삭제됐거나 git에 없어, 문서 문장까지만 추적됩니다. checkpoint 파일은 열지 않았습니다.

## 요약

외부 주장의 code 사실은 대부분 맞습니다. 틀린 곳은 주로 출처, 분모, 해석입니다. Priority 1 판정은 다음과 같습니다.

| 후보 | 판정 | 핵심 근거 |
|---|---|---|
| A1 Factor Decomposition | 추가 검증 후에만 판단 가능 (Architecture 변경 + 재학습 필요) | 정확히 이 형태는 시도된 적이 없음. 가까운 세 실험은 모두 BMW27에서 fidelity를 잃음. frame time 이득은 1.5 ms 이하 |
| B3 Sensitivity-aware Reuse | 작은 room에서는 기존 증거로 반증됨 | WL149A에서 미분 가중 거리와 oracle 선택을 이미 시도했고 E 편차가 같았음 |
| B2 R-D Cost Calibration | 부분적으로 해결됨 | 형식은 이미 D + λC. budget에서 λ를 찾는 것은 가능하지만 손 값이 budget으로 옮겨갈 뿐임. 국소 오차는 calibration 문제가 아님 |
| B5 Chain Surface | 근거 부족으로 판단 불가 | 두 예외의 검증은 간접광 1.4 %인 scene 하나에서 자기 image끼리 비교한 것뿐임 |
| A8 Source Cache Independence | 현재 구조에서 직접 적용 가능 | 결합은 수학적 의존이 아니라 실행 경로와 data structure. plan 문서와 대부분 중복 |

---

## A. Current Architecture Assessment

### A.1 실제 구조와 비용 위치

- **Composition** (`coflo_total`): q = S s, E1 = C q, E = generator(geometry, s), G = S(E1 + E), R = S(E1 + C G). response 3회, coupling 2회입니다. generator가 없으면 R = S E1입니다.
- **Generator:**
  - token(128)은 27개 feature와 message passing 3 round(`F @ msg`, 전체 patch 평균)로 만듭니다. feature는 위치, normal, tangent, log area, response feature 16개, open fraction입니다.
  - c `[64, 3, 16, 5]`와 a `[64, 3, 16, 16]`은 token, world bin direction, local bin direction, bin embedding을 읽습니다.
  - Q `[3, 24, 16]`와 P `[3, 16, 24]`는 token만 읽습니다.
- **개념식과 다른 점:**
  - g는 scene 전체에 `[3, 24]` vector 하나입니다. source moment에서 E로 가는 learned Global operator는 colour당 rank 24 이하입니다.
  - node mode B `[16, 2401]`는 patch별로 만들지 않고 모든 patch가 공유하는 learned parameter입니다.
  - relation F는 token을 통해서만 들어갑니다.
- **Factor reuse:** geometry가 바뀌면 token 전부, Q·P 전부를 다시 만들고, c·a만 tolerance 0.1로 선택합니다.
- **비용 위치** (4 spp, RTX 5080, 2027-01-01 development motion, view 없는 `update()`):

| ms | Dining Room | LR3 |
|---|---|---|
| source state | 1.8 | 35.6 |
| update (poses, relation rays) | 3.3 | 9.6 |
| coupling | 3.9 | 7.9 |
| responses | 0.9 | 3.4 |
| generator | 0.7 | 1.5 |
| build | 12.2 | 60.0 |
| frame (`update(view=)`) | 13.6 | 62.6 |

- generator stage는 이전 기록(WL157, WL160)에서는 2.4~2.6 ms였습니다. 그중 c·a 생성은 0.66 ms(Dining Room), 1.48 ms(Spaceship)입니다.
- Spaceship은 WL161A 이후 stage table이 없고, frame만 18.4 ms(generator) / 13.5 ms로 기록돼 있습니다.

### A.2 외부 주장 C01~C19 판정

| 주장 | 판정 | 조건과 교정 |
|---|---|---|
| C01 Generator 의존성 | 맞음 | 27 feature 중 16개는 geometry가 아니라 material response |
| C02 Factor reuse 규칙, tolerance 0.1 | 맞음 | 기준은 이전 build가 아니라 그 factor를 만든 시점의 token |
| C02 BMW27 수치 (4.6→6.2 %, 13 %, 100 %, 4.7→7.5 %) | 맞음 | 분모가 다름: WL140B는 차의 6,534 patch, WL160은 전체 17,797 patch. 100 %는 turn test(0.262 rad > 0.1) 때문. 140B weights는 현행이 아니고, 재학습한 weights의 kept/anew 쌍은 기록 없음 |
| C03 Factor 비용 | 맞음 | 0.06~0.09 ms는 그 frame에서 다시 만든 204개 / 638~703개 patch 분 |
| C04 Position-free 실험 | 대체로 맞음 | 아래 세 항목은 다름 |
| C04: WL160이 picture에서 fidelity를 잃음 | 과거에는 맞았으나 현행과 다름 | cover test 수리 후 picture는 동등 |
| C04: WL160A에서 같은 학습 조건일 때 position-free가 뒤짐 | 틀림 | whole floor 학습 시 현 generator가 네 행 모두 더 나쁨 (21.0/20.7/24.7/18.4 대 10.6/12.2/16.2/13.4 %) |
| C04: target 오류가 BMW27 수치에 영향 | 틀림 | Dining Room 학습에만 해당 |
| C05 Dense matrix `_far`, `_F` | 맞음 | generator가 있을 때만 allocate. BMW27에서 두 matrix는 산술로 2.52 GB, 기록된 peak는 14.2 GB |
| C06 WL140E loss 설정 | 맞음 | surface에서는 incident E가 아니라 outgoing S E의 방향별·위치별 합을 감독 |
| C06: 현행 학습 경로 전체로 일반화 | 틀림 | `train()` default에는 joint term(chunk=48)이 있음. 제외는 WL140A에서 측정 후 결정 |
| C07 StepShares | 맞음 | "절반만 감독"은 `steps_per_record=4`가 `turns=8`보다 작아서 생김. 140E 2단계는 record 재방문 없음 |
| C08 Spaceship 12.6 / 13.0 / 23.3 % | 맞음 | 영상 오차가 아님. learned Global outgoing light S E의 patch별 flux 상대 L2. 같은 weights의 영상 오차는 0.93~2.25 %. 광량비는 scene 전체 값 |
| C09 R-D 형식, PRICE, HOLDS, nominal area | 맞음 | HOLDS는 numbers > 1일 때만 더해짐 |
| C10 armrest 15.2 % / 0.4 % | 수치 맞음, 출처 틀림 | WL156/156A가 아니라 WL158A §4. 두 번 산란한 빛만, generator 없음, 7,052 patch partition |
| C10: 현행 code에서도 같은가 | 확인 불가 | 이후 partition과 cover 규칙이 바뀌었고 재측정 기록 없음 |
| C11 WL161B | 맞음 | oracle 상한, frame 0만, generator 없음. 세분화한 것은 state lattice가 아니라 setup 시 patch size |
| C12 Sparse recomposition 실패, 수치 | 맞음 | WL161의 상한 8.2 / 16.4 ms는 옛 commit 기준. 구현 시점에는 1.4 / 0.6 ms만 남아 있었음 |
| C12: WL161A 이득 중 sparse recomposition 기여 | 틀림 | 기여는 0 (만들었고, 느렸고, 버림). 이득은 stream과 host 작업 정리 |
| C13 Environment와 source cache 결합 | 맞음 | gate는 네 조건 중 하나. 2^21 point 상한도 같이 꺼짐 (A8 참조) |
| C14 LR3 수치 | 수치 맞음, 출처 틀림 | WL163이 아니라 plan 문서의 development 측정 |
| C14: 60.5→47.1 ms의 단위 | 맞음 (frame time) | place + update + image 4 spp. 다른 commit(`422d9d56`), 다른 scene 판(7,052 patch), git에 없음 |
| C15 flux-only, COARSE=4 | 맞음 | B5 참조 |
| C15: "일부" mirror·glass | 틀림 | lobe가 direction bin보다 좁은 모든 chain surface의 non-diffuse patch 전부. polished metal 포함 |
| C16 1.4 / 12.2 / 17.9 % | 수치 맞음 | 12.2와 17.9의 출처는 WL140E와 WL162. WL161B의 "12.2"는 길이(m) |
| C16 해석 | 타당 | WL158E와 WL162 스스로 같은 한계를 적어 둠 |
| C17 ROUNDS=2 | 맞음 | read state(camera readout)에만 적용. "3회는 blur"는 CPU bench의 단일 object(jug) 기록 |
| C18 고정 visibility sampling | 맞음 | 난수 없음. pattern은 patch에 묶여 body와 함께 움직임 |
| C18: 오차 크기, flicker | 확인 불가 | 16을 바꾼 측정 없음. WL158D의 flicker는 relation이 아니라 camera와 sky ray |
| C19 기타 상수 | 대체로 맞음 | 아래 세 항목은 다름 |
| C19: octaves 10, shares (0.95, 8)가 `coflo/` 값 | 틀림 | `coflo/` default는 0과 None. `experiments/`의 driver 설정 |
| C19: AROUND가 LR3 sofa를 가림 | 과거에는 맞았으나 현행과 다름 | WL158B에서 수정 (picture 8.16→7.70 %, 팔걸이 옆 벽 −14.9→+0.1 %). 벽에 붙은 물체와 slab용 길이로 AROUND=2는 남아 있음 |
| C19: 1 %, 2 %가 sampling noise에서 도출 | 확인 불가 | 값을 정한 뒤 두 operator에서 사후 확인한 기록만 있음 |

### A.3 외부 검토자가 잘못 이해한 부분 중 판단에 영향이 큰 것

- **A1:** "동적 의존성을 Q·P에 집중"은 현행 규칙에 이미 절반 들어 있습니다. Q·P는 항상 새로 만듭니다.
- **B5:** WL158E의 "작은 영상 오차"는 path tracing 대비가 아니라 우리 noise-free image의 전후 비교(75~99 dB)입니다.
- **B5:** COARSE는 receiver 쪽 한계만이 아니라 같은 link의 sender 쪽 한계에도 곱해집니다. receiver patch가 실제로 flux-only인지도 검사하지 않습니다.
- **A7:** 23.3 %를 영상 실패로 읽으면 안 됩니다. WL140E는 원인을 귀속하지 않았고 light 가중을 "추측, 시험 안 함"이라고 적었습니다.
- **A2:** dense matrix는 기록된 memory의 주 항이 아닙니다. 7,680 patch 미만에서는 `KeptFactors.c`(patch당 61,440 byte)가 두 matrix보다 큽니다.

### A.4 Code와 중심 문서의 불일치 (수정하지 않음)

- **Architecture.md "Order of the steps":** source와 camera stream이 sky map이 있을 때만 켜진다는 조건이 없습니다 (`first_hit.py:493, 505`).
- **Architecture.md:58:** 한 문단 안에 "좁은 lobe와 glass boundary는 모든 direction node를 보유"와 "chain surface는 flux만"이 함께 있습니다. default에서는 뒤쪽이 맞습니다.
- **Architecture.md:31, heuristics 3.14:** COARSE를 receiver 한계로만 적었습니다. 어느 patch도 방향을 갖지 않는 surface가 sender일 때 lobe를 무한대로 두는 완화는 어느 문서에도 없습니다.
- **heuristics.md 3.6:** WL158B 이전 규칙을 적고 있습니다.
- **heuristics.md 3.10, 3.11:** driver 설정을 `coflo/` 값으로 적었습니다.
- **heuristics.md 3.1:** HOLDS의 조건(numbers > 1)이 빠졌습니다. "다른 surface는 들어가지 않는다"는 nominal이 carrier 전체 최소 patch size라는 code와 어긋납니다.
- **heuristics.md §4:** 16 segment와 16 ray를 noise/time으로 분류했지만 난수가 없어 bias입니다. 2^21 point 상한은 sky map이 있을 때만 적용됩니다.
- **`standing_light.py` docstring:** "emitter가 움직이면 아무것도 보존하지 않는다"고 하지만, code는 sky map이 있으면 서 있는 emitter의 빛을 보존합니다.

---

## Priority 1 전체 검토

### A1. Generator Factor Dependency Decomposition

1. **Implementation Fact.**
   - 크기는 patch당 c 15,360개, a 49,152개, Q와 P 각 1,152개입니다.
   - factor는 자기 stream에서 first response, first coupling과 나란히 만듭니다.
2. **Premise Verification.**
   - 맞는 부분: c·a가 world bin direction을 읽고 Q·P는 token만 읽습니다.
   - 교정: WL149A에서 factor 한 종류만 시작 pose 것으로 유지했을 때 E 편차(중앙값 / 최대, %, room 4개)는 다음과 같습니다.

     | 유지한 factor | 중앙값 | 최대 |
     |---|---|---|
     | c | 0.000~0.016 | 0.07 |
     | Q | 0.015~0.057 | 0.31 |
     | P | 0.08~0.48 | 2.1 |
     | a | 0.007~0.24 | 0.95 |

   - c는 이미 사실상 변하지 않습니다. 후보 A(c만 유지)는 현행과 거의 같아 남는 이득이 없습니다.
   - P가 edit에 가장 많이 변하는 factor이고, 현행은 그것을 항상 새로 만듭니다.
3. **Historical Evidence.**
   - WL145 PersistentGenerator: pose-free factor. edit마다 ray를 쏘아 owner가 부적합 판정했습니다.
   - WL160 RelayBody: c, Q, P, a 모두 고정 token에서 만들고 geometry는 form-factor relay가 담당합니다. factor 재생성은 0입니다. LR3 sofa 5.6 대 3.7 %, BMW27 10 % 이동 6.8 대 4.7 %, Spaceship stand 44 대 19 %로 뒤졌습니다. form factor transport 허용 여부에 대한 owner 결정 대기로 멈췄습니다.
   - WL160 `carried`: Q·P를 없앴고, LR3에서 7~8 %(현 2.4 %)로 정체했습니다.
   - WL160B Relative: c·a가 load 시점의 bin direction을 읽습니다. 15° 회전에서 재생성 11 %(현 100 %). BMW27 held 9.8 대 6.8 %, LR3 2.00 대 2.16 %. 자체 종료 기준으로 끝났습니다.
   - WL149A: 현 generator의 factor를 물체와 함께 옮기면 11~25° 회전에서 E가 7~41 % 어긋납니다.
4. **Proposed Mechanism.**
   - c와 a는 object-local token(재질, 면적, label)과 local bin direction만 읽어 patch당 고정합니다. Q와 P는 현재 token에서 만듭니다.
   - 결과적으로 receiver의 incident Global 분포는 (64 bin × 16 place mode) 1,024차원 공간의 고정된 16차원 부분공간에 갇힙니다. P는 그 안의 좌표만 바꿉니다.
   - 현 generator는 a가 world direction을 읽어 부분공간 자체가 회전과 주변 배치에 따라 바뀝니다.
5. **Difference from Prior Attempts.**
   - "c·a는 고정 token, Q·P는 현재 token"이라는 조합은 시도된 적이 없습니다. 새 가설입니다.
   - 이웃한 세 실험(Relative, RelayBody, carried)은 모두 BMW27 또는 LR3에서 fidelity를 잃었습니다.
6. **Formulation Impact.** 추론 수식은 유지되지만 factor의 입력이 바뀌므로 generator 재학습이 필요합니다. 기존 checkpoint와 호환되지 않습니다. 후보 D(일부 basis 유지 + residual)는 새 representation입니다.
7. **Fidelity & Reusability Risk.**
   - 고정 16차원 basis가 배치와 회전에 따른 입사 방향 분포의 변화를 담을 수 있는지가 핵심입니다.
   - factor는 source와 무관하므로 relighting에는 영향이 없고, 고정이므로 누적 오차도 없습니다.
8. **Performance & Scalability.**
   - 없어지는 것은 다시 만드는 c·a의 생성(0.66~1.48 ms, 다른 단계와 겹침)과 host의 개수 대기 한 번입니다.
   - token(F와의 곱 3회), Q, P, E 합성은 매 build 모든 patch에서 남습니다.
   - WL149A는 "20 patch를 만들 때와 60 patch를 만들 때 시간이 같다"고 기록했습니다.
   - memory는 그대로입니다. BMW27에서 kept factor가 16 GB card에 들어가지 않는 문제는 풀지 못합니다.
   - 성능 근거로는 약하고, 가치는 "방향 factor를 100 % 재사용한다"는 주장 쪽에 있습니다.
9. **Implementation Difficulty.** `generator.py`, `kept_factors.py`, 학습 driver를 바꾸고 모든 scene의 weights를 다시 학습해야 합니다.
10. **Minimum Falsification Test (D1. 저장된 placement record에 F가 없으면 D2).**
    - 대상: 기존 weights로 두 placement의 a_old, a_new, P_new를 만들고, patch별로 a를 (bin × mode) × 16 행렬로 쌓습니다.
    - 비교: (i) a_old P' ≈ a_new P_new의 자유 최소제곱 잔차, (ii) 비음수 제약에서의 잔차, (iii) 실제 source moment로 만든 E의 잔차, (iv) 회전한 body에서 local frame 그대로 둔 경우와 bin을 회전 정렬한 경우.
    - 비교 대상은 부분공간과 E뿐입니다. c·Q와 P·a 사이에는 16×16 가역 변환의 자유도가 있어 factor 값 비교는 의미가 없습니다.
    - 기각 조건: (iii)의 E 잔차가 같은 placement에서 현행 tolerance 0.1 reuse가 만드는 E 편차보다 크면, 현 weights의 a를 P만 고쳐 재사용하는 길은 현행보다 나쁜 근사입니다.
    - 이 진단의 범위: 새로 학습한 persistent-a generator까지 반증하지는 못합니다. 그쪽에 대한 단서는 여러 placement에 걸친 a 부분공간 합집합의 유효 차원입니다. 16을 크게 넘으면 같은 크기의 고정 basis로는 현 출력을 재현할 수 없습니다.
    - Confound: seed 1개, weights가 partition과 cover 규칙 판에 묶임, 학습 범위 안팎 구분, TF32 오차 3e-4.
11. **Verdict.** 추가 검증 후에만 판단 가능합니다. 위 진단이 선행 조건입니다. 후보 A는 실익이 없습니다.

### B3. Sensitivity-aware Factor Reuse

1. **Implementation Fact.**
   - 기준은 token의 상대 L2 변화와 normal/tangent 변화(chord) 중 큰 값 ≤ 0.1입니다.
   - 검사는 geometry object가 바뀔 때만 합니다. 아무것도 가리지 않는 light edit에서는 다시 묻지 않습니다.
2. **Premise Verification.** 0.1과 비교 대상은 맞습니다. "같은 token 변화의 영향이 patch마다 다르다"도 맞습니다. token 거리와 실제 오차의 순위 일치는 0.32~0.89입니다.
3. **Historical Evidence.**
   - WL149A §2: 10 % patch를 다시 만들 때 선택 기준을 token 거리, generator 미분으로 가중한 거리, 실제 오차를 아는 oracle로 바꿔도 E 편차가 거의 같았습니다. token 거리는 oracle보다 room 중앙값으로 7 % 이하, 단일 edit으로 12 % 이하만 뒤집니다.
   - WL149A §5.6: 가중 거리는 순위를 더 잘 맞췄지만(0.64~0.98) E 편차가 같아 넣지 않았습니다.
   - WL149A §5.7: "남은 것은 oracle이 고를 것에 가깝다. 선택 개선으로는 더 얻을 수 없다."
   - 한계: 600~1,300 patch room 4개입니다. 큰 scene에서는 reuse 비용이 더 큽니다 (BMW27 7.5 대 4.7 %, 6.2 대 4.6 %).
4. **Proposed Mechanism.**
   - 실제 Δa를 구하는 방식은 다시 만드는 것과 같은 비용입니다. MLP의 Jacobian-vector product는 forward 한 번과 비슷합니다.
   - 만든 시점에 patch별 민감도 scalar를 저장하는 방식은 가능하지만, WL149A의 가중 거리와 본질적으로 같습니다.
   - 현재 light로 가중하는 방식은 light만 바꿀 때 재검사가 없어 stale factor가 기준 밖에서 쓰일 수 있습니다. 지시문의 금지 조건에 해당합니다.
5. **Difference from Prior Attempts.** 작은 room에서는 같은 접근이 이미 소진됐습니다. 남는 새 질문은 하나입니다: 큰 scene에서 oracle과 token 거리의 차이가 커지는가.
6. **Formulation Impact.** 근사 기준만 바뀌고 학습은 필요 없습니다.
7. **Fidelity & Reusability Risk.** 만든 시점과 비교하는 현행 방식이 누적을 막고 있습니다. light 가중을 넣으면 relighting 유효성이 새 위험이 됩니다.
8. **Performance & Scalability.** 다시 만드는 patch 수를 줄여도 시간에 보이지 않습니다 (WL149A §5.4, WL161A 0.66 ms). 오차 쪽 이득의 상한은 oracle 기준 7~12 %입니다.
9. **Implementation Difficulty.** 낮습니다 (`kept_factors.py` 한 곳).
10. **Minimum Falsification Test (D2).**
    - BMW27 또는 LR3의 held placement에서 세 가지의 S E 편차를 비교합니다: 모두 새로 만든 E, tolerance 0.1로 유지한 E, 같은 개수를 oracle 순서로 다시 만든 E.
    - 기각 조건: oracle과 현행이 trace noise 안에서 구별되지 않으면 큰 scene에서도 선택 기준 개선은 무의미합니다.
    - 같이 볼 것: "c·a 유지 + Q·P 새로"와 "넷 다 유지"를 나누면 BMW27의 차이가 어디서 오는지 알 수 있습니다.
    - Confound: 기록된 수치의 weights는 현행이 아닙니다. kept factor가 16 GB에 들어가지 않아 5080에서는 BMW27을 돌릴 수 없었습니다.
11. **Verdict.** 작은 room에서는 기존 증거로 반증됐습니다. 0.1은 sweep이 있고 누적이 없는 engineering parameter로 유지하는 것이 합리적입니다. 실제로 비어 있는 증거는 heuristics.md가 적은 대로 LR3, BMW27, Dining Room에서의 sweep입니다.

### B2. Rate-Distortion Cost Calibration

1. **Implementation Fact.**
   - 목적함수: J = (patch 면적 / nominal) × albedo × strayed + price × (numbers + 230, numbers > 1일 때만).
   - `strayed`는 균일 입사광에서 다른 outgoing bin으로 나가는 flux 비율이고, form과 material마다 scalar 하나입니다.
   - 선택은 renderer 생성 시 한 번이며 pose와 light는 들어가지 않습니다.
   - 규칙이 결정하지 않는 곳이 셋 있습니다: chain surface(무조건 flux-only), analytic surface(surface 전체가 가장 큰 form), Playground(price 없음).
2. **Premise Verification.** 전제는 맞습니다. 교정할 점은 세 가지입니다.
   - D는 국소 오차가 아니라 평균값입니다.
   - 230은 품질이 아니라 frame time fit입니다 (Dining Room, 5080: patch당 0.0034 ms, float 백만 개당 0.065 ms).
   - nominal은 carrier 전체의 최소 patch size입니다. 다만 default에서는 모든 surface가 scene의 patch size를 쓰므로, 명시적 sizes override가 있을 때만 다른 patch의 선택이 바뀝니다.
3. **Historical Evidence.**
   - WL156 sweep (Dining Room만, 1 spp):

     | price | floats | ms | block 오차 |
     |---|---|---|---|
     | 2e-5 | 43.4 M | 18.3 | 0.46 % |
     | 4e-5 | 25.3 M | 16.0 | 0.57 % |
     | 7e-5 | 10.0 M | 13.3 | 0.87 % |

   - WL156은 "price는 누군가 고르는 수로 남는다"고 적었습니다.
   - BMW27은 4e-5에서 14.2 GB라 5080에 들어가지 않아 4e-4로 그렸습니다 (WL140D). 실제로는 scene마다 price가 다르게 쓰였습니다.
4. **Proposed Mechanism.**
   - **Budget에서 λ:** 모든 patch가 같은 λ로 argmin(D + λC)을 풀면 그 비용 수준에서 최적이고, 현행이 이미 그 구조입니다. budget에서 λ를 이분 탐색하는 비용은 setup 한 번이라 무시할 수 있습니다.
   - **이산 문제의 한계:** λ로는 하한 볼록 껍질 위의 해만 얻습니다. 임의의 budget을 정확히 채우지 못하고, 어긋남은 patch 하나의 form 한 단계 크기입니다.
   - **Nominal 상수:** budget에서 λ를 정하면 D 전체에 곱해지는 상수는 λ 재조정으로 정확히 상쇄됩니다. nominal area 문제는 이 방식에서 사라집니다.
   - **충돌:** budget 방식에서는 asset을 추가하면 λ가 바뀌어 기존 patch의 form이 바뀝니다. 현행 고정 price는 patch마다 독립입니다. 전체 budget 준수와 local edit에 대한 안정성은 함께 가질 수 없습니다.
   - **HOLDS:** memory와 time에 같은 cost model을 쓸 수 없습니다. time은 float 수에 비례하지 않습니다 (594.8 M에 57.6 ms, 25.3 M에 16.0 ms). form 종류 수(part 11→5에서 17.7→16.1 ms)와 2^29 byte 임계(넘으면 state를 build 사이에 보존하지 못함)가 계단을 만듭니다.
5. **Difference from Prior Attempts.** WL156은 λ를 손으로 sweep했고 budget 탐색은 하지 않았습니다. heuristics.md 3.1이 이 방향을 이미 적어 두었습니다.
6. **Formulation Impact.** 선택 규칙만 바뀝니다. 다만 generator와 Reconstructor의 weights는 특정 form 선택에서 학습됐습니다. 같은 weights로 price를 바꿔 쓴 기록(WL140D)은 있습니다.
7. **Fidelity & Reusability Risk.**
   - rigid edit에는 영향이 없습니다.
   - 국소 실패(armrest)의 원인은 D가 patch 면적에 비례해 작은 patch가 방향을 갖지 못하는 데 있습니다. λ나 HOLDS를 보정해도 풀리지 않습니다. 2e-5에서 나아진 것은 그 patch가 문턱을 넘었기 때문입니다. 이것은 B1(오차 정의)의 문제입니다.
8. **Performance & Scalability.** 직접적인 성능 이득은 없습니다. 이득은 memory에 맞는 λ의 자동 선택(BMW27 문제의 자동화)입니다.
9. **Implementation Difficulty.** 낮습니다. cost model 검증이 실제 비용입니다.
10. **Minimum Falsification Test (D1).**
    - `evaluation/156/summary.json`의 sweep 행과 WL140D의 BMW27 두 점으로 확인합니다: float 수와 peak memory가 scene 사이에서 같은 관계인지, patch 수·float 수·part 수로 ms가 같은 계수에 맞는지.
    - 기각 조건: 같은 계수로 두 scene을 함께 설명하지 못하면 runtime budget에서 λ를 도출하는 길은 성립하지 않고 memory budget만 남습니다.
11. **Verdict.** 부분적으로 해결됨. memory budget에서 price를 도출하는 것은 직접 적용 가능하지만 손 값을 budget으로 옮기는 것입니다. runtime budget 도출은 비용이 가산적이지 않아 근거가 부족합니다.

### B5. Chain Surface Representation & Coupling

1. **Implementation Fact.**
   - **Flux-only:** price가 설정되고 chain이 있을 때, chain surface 위의 non-diffuse patch는 규칙의 선택과 무관하게 수 하나만 보유하고 평균 albedo의 diffuse처럼 응답합니다. chain surface 판정은 surface당 probe 하나(lobe half-angle < 22.5°)이거나 dielectric입니다.
   - **COARSE=4:** receiver의 surface가 chain surface이면 link의 양쪽 한계에 4를 곱합니다.
   - **경로 소유:** source → chain → 첫 non-chain surface는 ray record가 담당합니다. 한 번 산란한 빛이 chain surface를 만나는 경로(Light → Diffuse → Mirror → Diffuse)는 state가 담당합니다.
   - generator가 없으면(R = S E1) 이 경로는 아예 없습니다. chain patch가 아무것도 내보내지 않습니다. `coflo_total`을 직접 읽어 확인했습니다.
2. **Premise Verification.** A.2의 C15, C16과 같습니다. 추가로, 현 scene generator(WL140D, 140E)는 COARSE=4인 relation의 F로 학습됐습니다.
3. **Historical Evidence.** WL158E (original Spaceship, generator 있음, 4 spp):

   | 단계 | ms | 전 단계와의 차이 |
   |---|---|---|
   | chain surface flux-only | 34.8 → 30.0 | 75~85 dB |
   | canopy flux로 응답 | 29.5 → 25.6 | 66~72 dB |
   | COARSE 4 | 23.9 → 22.6 | 95~99 dB |
   | COARSE 16 (버림) | 22.2 | 62 dB, 빛 0.1 % 손실 |

   - WL158E는 "그 빛이 중요한 scene에서는 재지 않았다"고 적었습니다.
   - WL162는 pillar scene에서 재려다 하지 않았고 "뒤지는 원인의 일부일 수 있다"고 적었습니다.
   - WL140E의 모든 order arm은 두 예외를 포함한 채 pillar와 floor에서 reference 빛의 98.9 %, 97.9 %였고 원인은 귀속되지 않았습니다.
4. **Proposed Mechanism.**
   - **잃는 정보:** mirror에서는 입사 방향과 정반사 방향이 모두 사라지고, 반사율도 실제 각도가 아닌 균일광 평균이 됩니다. compiled glass는 어느 place에서 나오는지는 보존하고 굴절 방향은 입구와 출구에서 잃습니다.
   - **3.1 규칙과의 관계:** mirror는 `strayed`가 1에 가까워 3.1의 규칙을 그대로 쓰면 항상 방향 보유가 이깁니다. 예외의 논거는 오차가 작다는 것이 아니라 "그 오차가 직접 읽히지 않는다"는 것입니다.
   - **"다음 receiver 오차" 기준의 문제:** 이를 수치화하려면 두 가지 중 하나가 필요합니다. chain patch가 받는 산란광의 비중(light 의존) 또는 그 patch가 비추는 surface의 배치(pose 의존). 어느 쪽이든 "면적과 재질만으로 setup 한 번"이라는 현재 성질을 깨고, 후자는 edit마다 state layout이 바뀔 수 있습니다.
   - **COARSE의 논리:** flux-only receiver는 입사 방향을 구분하지 않으므로 방향 해상도 완화는 성립합니다. 그러나 link는 가시성과 7×7 place 분포도 결정합니다. "방향을 갖지 않으니 bin 기준이 무의미하다"는 논거는 place 분해능에는 적용되지 않습니다. 4라는 값에는 근거가 없습니다.
5. **Difference from Prior Attempts.** state × link의 2×2 비교는 기록에 없습니다. WL158E는 순차 적용이었습니다. 간접광이 큰 scene의 측정도 없습니다.
6. **Formulation Impact.** 예외 제거(3.1 규칙 적용, COARSE=1)는 근사를 줄이는 방향입니다. 새 기준 도입은 근사를 하나 더하는 것입니다.
7. **Fidelity & Reusability Risk.**
   - 간접광이 큰 scene에서 해당 경로가 diffuse로 바뀌고 flux만 보존됩니다. camera가 그 state를 직접 읽지 않아도 그 빛을 받는 diffuse surface는 읽습니다.
   - COARSE를 바꾸면 generator 입력 분포가 바뀌어 재학습이 필요할 수 있습니다.
8. **Performance & Scalability.** original Spaceship에서 두 예외는 합쳐 약 10 ms를 줄였습니다 (4,551 patch 중 3,161이 chain surface). Dining Room에는 그런 surface가 적어 영향이 작습니다.
9. **Implementation Difficulty.** link 쪽 switch는 있습니다 (`clusters=dict(coarse=1.)`). state 쪽은 renderer 인자가 없어 WL158E는 runtime 치환으로 했습니다.
10. **Minimum Falsification Test (D2).**
    - Spaceship among pillars와 bright floor에서 {flux-only, price 규칙} × {COARSE 4, 1}의 noise-free image를 path tracing과 비교합니다. 영상 전체가 아니라 chain surface가 비추는 영역의 국소 오차를 봅니다.
    - 기각 조건: 정밀한 쪽이 reference에 더 가깝고 그 차이가 seed 변동을 넘어 해당 영역에 모이면 "읽히지 않으므로 보이지 않는다"는 가설을 기각합니다.
    - Confound: generator가 COARSE=4로 학습됐고, generator 없는 default 경로에는 이 빛이 없습니다. 비교는 generator를 뺀 모든 order arm(`explicit_total`)이 깨끗합니다. pillar 하부의 원인 미상 stripe(1~2 %)와 섞일 수 있습니다. WL158E의 "정밀"은 price 규칙이지 모든 방향이 아닙니다.
11. **Verdict.** 근거 부족으로 판단 불가입니다. 다음 receiver 오차 기준으로의 일반화는 기대 효용이 낮습니다. 남는 실질 선택지는 예외 유지, COARSE=1, 3.1 규칙으로의 흡수 중 하나를 측정으로 고르는 것입니다.

### A8. Source Cache Independence

1. **Implementation Fact.**
   - gate는 `_take_sky` 하나입니다. 조건은 sky 요청, kernel tracer, points에서 온 source state, environment 존재의 네 가지입니다.
   - 이 gate에 달린 것은 아홉 가지입니다: SkyMap, StandingLight, KeptRays, lobed patch의 kept answer(Stood), source stream, build 옆의 camera ray, 2^21 point 상한, unread chain patch로의 ray 생략, camera의 sky map 읽기.
   - environment가 없어도 켜져 있는 것: relation ray 선발송, cluster relation, StandingChains와 그 stream, KeptFactors와 그 stream, exposure.
   - point 상한이 꺼지면 모든 patch가 36×36 point를 묻습니다. LR3는 code상 build당 927만 point입니다 (상한은 약 210만).
2. **Premise Verification.**
   - C13은 맞습니다.
   - StandingLight는 수학적 의존이 없습니다. class에 sky 없는 분기가 있고 test도 그 분기를 돕니다.
   - KeptRays는 "지금의 빛 = 서 있는 shape를 지난 빛 − 움직이는 shape가 가져간 빛"이라는 식 자체는 sky와 무관합니다. 구현이 SkyLight와 sky map 갱신 호출에 묶여 있습니다.
   - stream은 실행 경로 조건뿐입니다.
   - environment가 있을 때는 서 있는 area emitter의 빛도 같이 보존합니다. "environment는 light source의 한 종류"라는 통합은 data structure에 이미 절반 들어 있습니다.
3. **Historical Evidence.**
   - plan 문서는 미착수 상태입니다.
   - 12-30 임시 시도는 StandingLight만 손으로 켰습니다. frame 60.5 → 47.1 ms, source 34.8 → 20.4 ms. 보존한 빛과 새로 물은 빛의 비는 전체 0.9997, patch별 차이 0.65 %(noise 0.47 %)였습니다.
   - Dining Room은 전부 켜진 상태에서 source 1.8 ms입니다.
4. **Proposed Mechanism.** 지시문의 네 의존성은 현 code에 대응물이 있습니다.

   | 의존성 | 현 code |
   |---|---|
   | Light / Emitter | SkyLight (environment 없으면 오류) |
   | Static Visibility | StandingLight의 합, KeptRays의 segment |
   | Dynamic Visibility | mover box를 만나는 ray만 다시 묻는 부분 |
   | Receiver Pose | 움직이는 patch는 매 build 전부 다시 |

   - 필요한 것은 "camera가 읽는 sky 지도"와 "source cache"의 결합을 푸는 정리입니다: emitter만 있는 SkyLight 허용, `KeptRays.serves`와 내부 sky 호출의 선택화, `_update`의 stream 조건, point 상한의 공통 적용.
   - 상황별 validity는 현재 규칙이 대부분 정의하고 있습니다. emitter 이동은 그 emitter 것만 다시 묻고(map 있을 때 구현됨), 새로 움직이는 shape는 재수집(8 pass 즉시, 64까지)합니다.
   - 밝기만 바꿀 때는 현재 전부 새로 만듭니다. visibility와 radiance를 나누면 재사용할 수 있는 유일한 미구현 부분입니다.
5. **Difference from Prior Attempts.**
   - plan §3의 2번(lamp 빛 보존)과 3번(map 없이 stream)과 정확히 겹칩니다.
   - plan에 없는 것은 네 가지입니다: point 상한의 결합, unread chain patch ray 생략의 결합, 밝기 변경 시 visibility 재사용, 새로 움직이는 shape의 재수집 비용.
6. **Formulation Impact.** 식과 추정량은 그대로입니다. representation과 학습에 영향이 없습니다.
7. **Fidelity & Reusability Risk.**
   - 움직이는 shape가 가져가는 빛을 매 build 묻는 한 lag는 없습니다.
   - 임시 시도는 patch 합만 비교했습니다. patch 안 cell의 그림자는 확인되지 않았습니다.
   - emitter가 움직이는 scene에서는 이득이 없습니다.
   - LR3에는 lamp가 하나뿐이라 이 scene에만 맞춘 규칙이 될 위험이 있습니다.
8. **Performance & Scalability.**
   - 근거는 비공식 시도 하나(source 34.8 → 20.4 ms)입니다.
   - 남은 20 ms의 구성은 측정되지 않았습니다. plan은 "모든 standing patch가 가져간 빛을 묻는 것"과 "움직이는 object의 patch가 전부 다시 묻는 것"을 들었습니다.
   - KeptRays와 point 상한까지 적용했을 때 Dining Room 수준에 가까워진다는 근거는 없습니다.
   - camera를 build 옆에 두는 이득은 LR3에서 image 2.7 ms 이하입니다.
9. **Implementation Difficulty.** 중간입니다. `first_hit.py`, `direct_source.py`, `kept_rays.py`, `standing_light.py`, `sky_light.py`가 대상이고, renderer는 WL132 session 소유라 조정이 필요합니다.
10. **Minimum Falsification Test.**
    - D0로 확정된 것: 결합은 수학적 의존이 아닙니다.
    - D2: LR3에서 현행, StandingLight만, mover box 제한 추가, point 상한 추가의 네 단계로 source stage 시간과 cell 단위 빛을 traced light와 비교합니다.
    - 성능 기각 조건: 네 단계 뒤에도 남는 시간이 움직이는 object의 patch가 다시 묻는 것으로 귀속되면, 그 부분은 cache 문제가 아니라 Light Transport 자체의 비용입니다.
    - Fidelity 기각 조건: cell 단위에서 보존한 빛과 새로 물은 빛의 차이가 새로 두 번 물은 것끼리의 차이를 넘는 경우입니다.
    - Confound: pose의 1.5e-13 m 반올림이 서 있는 shape를 움직이는 것으로 만드는 문제(10 ms), scene 판 차이(7,052 / 7,152 patch).
11. **Verdict.** 현재 구조에서 직접 적용 가능합니다. 별도 Architecture는 필요 없고 의존성 정리로 충분합니다. 이득의 크기는 확정 수치가 없습니다.

---

agent 9개의 원문 대조 결과(판정별 file:line과 인용문)는 `C:\Users\dna10\AppData\Local\Temp\claude\s\413803985122\scratchpad\review` 폴더에 group별 text로 있습니다. 임시 위치라 보존이 필요하면 말씀해 주세요.

2차 보고(나머지 A·B 후보, 휴리스틱 전수 분류, Dependency & Conflict, Decision Table, COMPLETION CONDITION 답변)는 이 1차 보고를 확인해 주시면 진행하겠습니다.
