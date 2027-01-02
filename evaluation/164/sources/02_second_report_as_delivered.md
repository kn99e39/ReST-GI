# 2차 보고: 나머지 후보, 휴리스틱 전수 분류, Dependency & Conflict, Decision Table

**기준:** 1차와 같습니다 (`Canonical_CoFLO` @ `1622738e`, D0만 수행, 실행·수정 없음). 추가로 직접 읽은 것은 [docs/heuristics.md](docs/heuristics.md) 전문, [PATCH_PARTITION_PRIOR_WORK_AND_ABLATION.md](docs/plans/PATCH_PARTITION_PRIOR_WORK_AND_ABLATION.md), WL129 판정, [generator.py](coflo/transport/generator.py)의 position encoding, sky/chain smoothing kernel입니다.

## 요약

- **버릴 수 있는 것:** A5(Sparse Recomposition 재시도), B3의 선택 기준 정교화, B4의 error-driven greedy partition, B6의 projection, B7의 frame별 재표본화. 모두 기존 기록이 같은 접근을 이미 다뤘거나 효용 상한이 작습니다.
- **이미 구현된 것을 다시 제안한 것:** C-B(Wiener shrinkage는 현행 식 그대로), B8의 response 쪽(singular direction 절단), B6의 "경계 구조 사전 계산", A5의 source 쪽 증분(Stood).
- **D0로 전제가 깨진 것:** A3의 "State 해상도만 세분화". patch 안의 공간 정보를 공급하는 세 경로(link, 근거리 ray, generator)가 모두 patch당 4×4입니다.
- **새 가설로 남는 것:** A1(1차), A4/A7의 coupling을 통과한 감독, A8의 밝기 변경 시 visibility 재사용, C-E의 대역 분리 position encoding. 넷 중 셋은 재학습이 필요합니다.
- **측정이 비어 있는 것:** A7(23.3 %의 원인), B5(1차), B7의 고정 pattern bias, B8의 generator rank.

---

## B. Architecture Optimization Review (A2~A7)

### A2. Dense Relation Matrix Elimination

- **전제:** 맞습니다. generator가 F로 하는 일은 `F @ msg(t)` 3회와 row sum(open fraction)뿐입니다. 두 matrix는 generator가 있을 때만 생깁니다.
- **이력:** matrix-free나 sparse 시도 기록은 없습니다. `_far`는 서 있는 link를 edit마다 다시 나누지 않으려고 둔 것입니다(`b7d32300`). 밀도 기록도 없습니다. code상 link 하나가 sender cluster의 보이는 patch 전부에 entry를 채웁니다.
- **효용과 위험:**
  - memory는 산술로 Dining Room 0.135 GB, LR3 0.41 GB, BMW27 2.52 GB(기록된 peak 14.2 GB 중)입니다. 상한 32,768 patch에서 8.59 GB입니다.
  - runtime 이득은 기대하기 어렵습니다. 지금 곱은 tensor core로 돌고 generator stage 전체가 0.7~1.5 ms입니다. link 단위 집계는 불규칙 접근이 더해지며, WL161A에서 같은 종류의 scatter가 순차 합보다 느렸습니다.
  - token이 scene 전체에 의존하므로 `_far @ msg`를 build 사이에 재사용할 수 없습니다.
  - F 값이 달라지면 generator 입력 분포가 바뀝니다. 값을 보존하는 방식만 해당됩니다.
- **판정:** memory 목적에 한해 추가 검증 후 적용 가능. runtime 목적은 예상 효용 낮음.
  - D1: 저장된 training record의 F에서 0이 아닌 entry 비율.
  - D2: link별 cluster 크기의 합(matrix-free 연산 수).
  - 기각 조건: 그 연산 수가 P²보다 작지 않거나, 목표 scene의 peak에서 두 matrix가 한계 항이 아닌 경우.

### A3. Adaptive Spatial Functional State

- **전제:** "lattice만 국소 세분화"는 성립하지 않습니다. patch 안의 공간 정보 공급원이 모두 4×4입니다: link의 16 segment, bin당 16 ray, generator의 place mode 16개. 36×36까지 가는 것은 source point뿐이고, 그 direct light는 camera가 직접 추적합니다. 세분화하려면 relation도 함께 세분화해야 하며, 이는 patch를 줄이는 것과 같은 비용 구조입니다.
- **이력:**
  - WL161B는 state lattice가 아니라 patch size를 줄였습니다. 위치는 오차를 알고 골랐고, generator 없이, frame 0만 쟀습니다.
  - 4 spp 이득: floor 0.5 +1.22 dB, Dining Room +1.11 dB, pillars +0.35 dB, original +0.03 dB.
  - Dining Room에서는 균일 ×0.7이 거의 같은 결과를 더 싸게 냈습니다 (39.45 dB / 13.7 ms 대 선택 39.59 dB / 14.1 ms).
  - WL129 Adaptive Patch Fitting은 채택되지 않았습니다.
  - Architecture.md:66은 현 patch-fitting 방향이 adaptive resolution이 아니라고 명시합니다.
- **효용과 위험:**
  - 상한은 위 oracle 수치입니다. 위치 탐색 비용과 learned Global light를 세분 위치에 얹는 방법은 측정되지 않았습니다.
  - 빛에 따라 해상도를 바꾸면 state layout이 frame마다 달라집니다. 보존되는 state buffer와 form별 batching(part 11→5에서 17.7→16.1 ms)에 불리합니다.
  - 이미 있는 가변 해상도는 chain map(2²~2⁷ cell)과 sky map의 두 층입니다. 둘 다 camera가 읽는 source 쪽 표현입니다.
- **판정:** Architecture 변경 필요, 근거 부족.
  - D2: 나머지 세 scene에서 같은 frame time의 균일 세분화와 oracle 선택을 비교합니다(explicit composition, generator 없음).
  - 기각 조건: 균일 세분화가 같은 시간에 같은 오차를 내면 적응의 여지가 없고 patch size 선택(B4) 문제로 환원됩니다.

### A4. Spatial-Angular Correlation Preservation

- **전제:** 절반만 맞습니다.
  - 현 scene generator의 loss는 patch당 방향별 합 64개와 위치별 합 25개만 보므로 예시의 두 분포를 구별하지 못합니다.
  - representation은 joint를 담을 수 있습니다(patch·channel당 rank 16).
  - 저장된 target에 joint 정보가 없습니다. record는 두 표만 보관합니다.
- **이력:**
  - WL140A에서 node 단위 항은 "두 합 옆에서 더하는 것이 없고 시간의 3/4을 쓴다"로 측정돼 빠졌습니다. 학습 끝에는 그 항의 noise가 신호의 5배였습니다.
  - 합만으로 학습한 뒤 node 단위 오차는 LR3 0.033, BMW27 0.453, Spaceship 0.161이었습니다.
  - WL140A는 "patch 안에서 빛이 어디 있는지의 오차는 image에서 대부분 사라진다"고 적었습니다.
- **효용과 위험 (제 해석):**
  - 합성 순서상 learned S E는 camera가 직접 읽지 않고 coupling을 한 번 더 지나서 읽힙니다.
  - 따라서 joint 오차는 sender patch가 여러 bin에 걸쳐 보이는 근거리 receiver에만 영향을 줍니다. 먼 receiver는 patch 전체를 한 bin으로 봅니다.
  - "coupling을 통과한 뒤 감독"은 node 항과 다른 가설입니다. noise가 link에서 합쳐지고 물리적 영향으로 가중됩니다. 다만 target을 새로 만들어야 하고(D3) 재학습(D4)이 필요합니다.
- **판정:** 기존 증거상 예상 효용 낮음. 남은 가설은 추가 검증 후 판단.
  - D2: explicit composition의 3차 outgoing state를 patch 안에서 두 marginal을 보존한 곱으로 바꾼 뒤 coupling을 한 번 통과시켜 원래와 비교합니다. 학습과 target이 필요 없습니다.
  - 기각 조건: receiver의 차이가 target의 두 half 사이 차이보다 작으면 joint 감독은 검증도 효과도 불가능합니다.

### A5. Dependency-driven Incremental State Update

- **전제:** 지시문이 든 여섯 조건 중 현 구조에서 성립하는 것이 없습니다.
  - 변경을 탐색 없이 아는 경우: source 쪽은 이미 그렇게 합니다(Stood가 차이만 응답).
  - 변경 범위가 구조적으로 제한되는 경우: generator가 있으면 성립하지 않습니다. g가 scene에 하나라 어떤 변화든 모든 patch의 E를 바꿉니다. 두 번째 coupling은 전부 다시 해야 합니다.
  - Global latent의 작은 변화만 갱신: ΔE = a P Δg는 E = a P g와 같은 비용입니다.
- **이력:** WL161A의 KeptLight는 8-bit 한계까지 정확했지만 느렸습니다(Dining Room 15.95~16.04 ms 대 15.55~15.61 ms). 구현 시점에 건너뛸 수 있는 상한은 탐색 비용을 빼기 전에 1.4 ms(Dining Room), 0.6 ms(Spaceship)였습니다.
- **효용과 위험:** LR3에서도 coupling 7.9 ms와 responses 3.4 ms는 frame 62.6 ms의 일부이고, 지배 항은 source 35.6 ms입니다. scene이 커져도 먼저 커지는 것은 source와 update입니다.
- **판정:** State Composition에 대해서는 기존 증거로 반증된 접근과 사실상 동일. 유효한 부분은 A8에 포함됩니다 (D0).

### A6. GPU Execution 및 Memory Traffic

- **전제:** 대부분 이미 적용됐습니다.
- **이력:**
  - 제거된 것: launch마다의 Dr.Jit kernel 기록, host 대기 82~110회→4회, 크기를 아는 read-back, ray 정렬과 OptiX 8, stream, pose 배열 전송.
  - WL133~135는 H2 시기의 standalone reader(Dr.Jit walk, NumPy composition, frame 수백 ms)가 대상이었습니다. 현 실행 경로가 아닙니다 (WL135B 머리말 기준).
- **기록에 남아 있는 비용:**
  - 첫 launch 전 host 0.6~0.9 ms.
  - build 하나가 launch 약 200개이고, WL157은 약 650조각 사이에 idle 2 ms를 쟀습니다.
  - covered point를 위한 host 대기 2회.
  - LR3의 update stage 9.6 ms는 plan 문서가 "아직 보지 않았다"고 적었습니다.
  - pose를 정확 비교해서 1.5e-13 m 반올림이 10 ms를 만든 사례가 있습니다.
  - Full HD에서 camera가 sample당 7.2 ms입니다(path tracing 1.6 ms). `experiments/camera_sample_cost`에서 pilot 단계이고 canonical이 아닙니다.
- **이득 없던 시도:** 모든 곱에 tensor core, 마지막 coupling에서 읽지 않는 patch 생략, 기존 kernel로 sender 줄이기.
- **판정:** 부분적으로 해결됨. 남은 항목은 직접 적용 가능하지만 이득 크기는 현 code에서 측정된 것이 없습니다.
  - D2: 현 commit에서 LR3 update stage의 내역과 launch 사이 idle 재측정.
  - 기각 조건: idle이 측정 반복 오차 안이면 kernel fusion과 CUDA graph는 대상이 없습니다.

### A7. Generator 학습 중요도

- **전제:** 설정은 맞고, 인과는 근거가 없습니다.
  - "절반만 감독"은 record당 4 step이 8 group보다 적어서 생깁니다. 나머지 group은 record 빛의 5 % 이하입니다.
  - 기대값으로는 전체 loss와 같습니다. 140E 2단계에서는 record를 다시 방문하지 않습니다.
- **이력:** WL140E는 23.3 %의 원인에서 target noise(4~5 %)를 배제했고, "빛으로 가중하는데 그 scene에서는 빛이 거의 floor와 backdrop에 있다"를 추측이라고 적었습니다. 시험은 없었습니다.
- **경쟁 가설에 대한 제 해석:** scene별 오차가 빛의 분포와 반대로 움직입니다.

  | patch 군 (%) | original | pillars | bright floor |
  |---|---|---|---|
  | ship (camera가 읽는 곳) | 12.6 | 13.0 | 23.3 |
  | floor, backdrop | 18.7 | 9.4 | 2.7 |

  - 이 양상은 빛 가중 가설과 맞습니다. 증명은 아닙니다.
  - coverage 가설과는 이 자료로 구별되지 않습니다. 둘 다 어두운 patch에 작용합니다.
  - 같은 weights의 image 오차는 0.93~2.25 %이고 worklog는 "picture에는 보이지 않는다"고 적었습니다.
- **효용과 위험:**
  - 중요도에 "다음 surface에 주는 영향"을 넣는 안은 A4의 coupling 통과 감독과 같은 장치입니다.
  - 어두운 patch의 가중을 올리면 noise가 bias가 됩니다. WL140A는 prediction으로 나누는 형태만 target noise에 bias가 없다고 보였습니다.
  - 학습 record는 placement당 trace가 하나라 half 간 교차 통계는 held record 8개에만 있습니다.
- **판정:** 근거 부족으로 판단 불가.
  - D1: held record에서 ship 오차를 95 % 집합 안과 밖으로 나눕니다. 자료는 LabServer69에 있습니다.
  - coverage와 빛 가중의 분리는 재학습(D4) 없이는 안 됩니다.
  - 기각 조건: 오차가 95 % 집합 안 patch에 같은 크기로 있으면 coverage와 가중 가설이 함께 기각되고 capacity 쪽이 남습니다.

---

## C. Heuristic Inventory & Replacement Review

### B1. Representation Routing의 오차 정의

- **전제:** 맞습니다. D는 균일 입사광 평균이고 다른 outgoing bin으로 나가는 flux만 셉니다. WL156도 "균일광은 가정"이라고 적었습니다.
- **이력:** 국소 실패 증거는 armrest 하나입니다. 현 partition(7,152 patch)에서의 재측정 기록이 없습니다.
- **효용과 위험 (제 해석):** 문제는 둘로 나뉩니다.
  - 입사 분포: 입사 node별 최악값이나 상위 분위는 같은 compiled operator에서 추가 추적 없이 나옵니다. 빛과 무관하게 setup에서 한 번 계산됩니다.
  - 면적 가중: D는 patch 면적에 비례하는 총 flux 오차인데, image 오차는 pixel 단위라 면적과 무관합니다. armrest의 원인은 이쪽입니다.
  - 국소 상한을 넣으면 손 값이 하나 더 생깁니다.
  - analytic surface에는 "surface 전체가 가장 큰 form" 규칙이 이미 있습니다. mesh의 매끄러운 영역에 같은 규칙을 쓰면 상수 없이 줄무늬를 없앨 수 있지만 memory가 늘고, 측정된 적은 없습니다.
- **판정:** 추가 검증 후 적용 가능.
  - D2: 현 code에서 armrest 재측정, 그리고 material별 form 순위를 평균과 최악값으로 비교.
  - 기각 조건: 현 partition에서 결함이 없으면 국소 실패 증거가 사라집니다. 두 순위가 같으면 최악값 기준은 price의 재조정일 뿐입니다.

### B4. Error-driven Patch Partition

- **전제:** patch size가 scene마다 손 값인 것은 맞습니다. count budget에서 size를 내는 함수(`budget_sizes`)는 이미 있습니다.
- **이력:**
  - WL129의 A1 arm이 제안과 같은 알고리즘입니다(위치·normal 분산 오차를 가장 많이 줄이는 greedy 분할, 같은 patch 수).
  - 판정은 APF-H1 CONTRACT_FAILED였습니다. 계약 조항을 빼고 읽어도 BMW27과 LR3에서 개선이 없었습니다.
  - APF-H3는 relation ray 배치를 바꾼 이득이 partition을 바꾼 이득보다 컸습니다.
  - plan 문서 §5의 normal 기반 기준은 미결정이고, 불규칙 patch라 lattice와 join을 다시 만들고 모든 generator를 재학습해야 한다고 적었습니다.
- **효용과 위험:**
  - 배치·camera·조명에 의존하는 기준은 제외됩니다. Hanrahan식 form factor 오차 세분화가 여기에 해당합니다.
  - WL161B에서 균일 세분화가 선택 세분화와 비슷했습니다.
  - partition은 12-30 이후 다른 session 담당입니다.
- **판정:** greedy 기하 오차 partition은 기존 증거로 반증된 접근과 사실상 동일. 남는 것은 "모든 scene에 하나의 patch size 규칙"이며 이는 user budget입니다.
  - D2: plan §5의 합을 현 atlas, grid, 최소화 partition에서 같은 patch 수로 계산합니다. renderer 변경이 없습니다.
  - 기각 조건: 현 atlas가 최소화 결과의 국소 최적 범위 안이면 그 기준으로는 더 얻을 것이 없습니다.

### B6. Patch Boundary Continuity

- **전제:** "경계 구조를 전처리로 만들어 재사용"은 이미 그렇게 돼 있습니다. 만나는 node의 대응은 renderer 생성 시 한 번 만들고, 매 frame에는 평균 kernel만 돕니다. read state에만 작용합니다.
- **이력:** WL153 CPU bench(jug)에서 경계 jump는 줄고 reference 대비 오차는 늘었습니다.

  | | join 없음 | 1 round | 2 round | 3 round |
  |---|---|---|---|---|
  | jump (%) | 29.2 | 16.1 | 13.1 | – |
  | reference 대비 오차 (%) | 29.2 | 28.6 | 30.2 | 31.6 |

  - rendered Dining Room에서는 block 오차가 6.68 → 6.37 %였습니다.
- **효용과 위험 (제 해석):**
  - 정확한 projection(B x = 0)은 반복 평균과 다른 연산입니다. 최소 변화이지 확산이 아닙니다.
  - 그러나 위 bench는 한계가 join이 아니라 patch별 state 오차임을 가리킵니다.
  - projection은 음수를 만들 수 있고, 현재의 볼록 평균은 그렇지 않습니다.
  - 시간 이득은 없습니다. 현 join은 "geometry, chains, assembling 1.4 ms" 안에 있습니다.
- **판정:** 예상 효용 낮음.
  - D2: WL153의 CPU bench에 projection을 넣어 reference 대비 오차를 비교합니다. bench script의 현재 위치는 확인하지 못했습니다.
  - 기각 조건: 1 round 평균보다 reference 대비 오차가 낮지 않은 경우.

### B7. Fixed Sampling과 Monte Carlo Sampling

- **전제:** 구분은 맞습니다. §4가 16 segment와 16 ray를 noise/time으로 분류한 것은 틀렸습니다(난수 없음, bias).
- **이력:**
  - 확률적 표본 쪽은 제안된 기법이 이미 들어 있습니다: cell 층화(36×36 중 1/4/9), 기대 기여에 따른 sky field 배분과 2 % 방어 표본, chain의 pilot과 node당 도달 수 기준, standing light의 누적 64 pass.
  - frame마다 같은 난수를 쓰는 것은 owner 결정(12-30)입니다. WL158D가 flicker를 camera와 sky ray로 추적한 뒤의 결정입니다.
  - 고정 쪽: 16은 한 번도 바꿔 본 적이 없습니다(WL154B §5). 관측은 정지 image 하나입니다(대비를 올리면 image 평균의 3~4 % 얼룩, 보통은 안 보임, 중앙값 +0.02 %).
- **효용과 위험:**
  - frame별 재표본화는 위 결정과 충돌하고, 보존되는 standing link를 무효로 만듭니다.
  - nested set(16 ⊂ 64)으로 부분 가시 link만 세분화하는 것은 결정론적이라 재사용과 양립합니다. 부분 가시 link의 비율은 기록에 없습니다.
  - F가 바뀌면 generator 입력이 바뀝니다.
- **판정:** 확률적 쪽은 부분적으로 해결됨(유지). 고정 쪽은 근거 부족.
  - D2: segment 수를 올린 relation을 기준으로 noise-free image를 비교합니다(explicit composition, 상수 변경 필요).
  - 기각 조건: 16과 기준의 차이가 seed 간 차이 안이면 적응 quadrature는 대상이 없습니다.

### B8. Rank 및 Basis 크기

- **전제:** response와 generator를 나눠야 합니다.
- **이력:**
  - response의 basis 크기는 이미 자료에서 정해집니다: albedo의 1 % 위 singular direction, 허용 오차 사다리 0.02~0.32, 800개 근처의 Columns/Mirror 전환(측정된 비용 교차점).
  - generator의 K 16, rank 24, mode 16은 scalar ECRO recipe에서 가져온 값이고 ablation이 없습니다.
  - WL140A는 place mode 16개의 최적 적합 잔차를 쟀습니다: LR3 0.015, Spaceship 0.055, BMW27 0.134.
- **효용과 위험:** generator의 크기는 GPU batching 때문에 고정 shape가 필요하고, 바꾸려면 재학습(D4)입니다.
- **판정:** response 쪽은 이미 해결됨(손 값은 허용 오차). generator 쪽은 근거 부족.
  - D1: 기존 weights와 저장된 geometry로 Global operator의 singular value 분포(24 중 유효 차원)와 patch별 a의 유효 rank를 봅니다. A1의 부분공간 진단과 같은 계산입니다.
  - 기각 조건: 유효 rank가 24보다 뚜렷이 작으면 rank 24는 bottleneck이 아닙니다.

### C-A. Exposure 및 Covered Surface

- **확인:** LR3 sofa 문제는 WL158B에서 수정됐습니다. 현행은 box 규칙입니다(thing은 자기 box 안만 덮고, 그 box 안에 통째로 서 있는 surface는 덮지 않음).
  - sofa의 covered 비율 48.0 → 13.9 %, picture 8.16 → 7.70 %.
  - WL158F 추가분: LR3 정지 3.56 → 3.39 %.
- **남은 것:**
  - AROUND=2가 벽에 붙은 물체와 slab의 길이로 남아 있습니다.
  - 좌석 아래 띠가 너무 밝습니다(조사 안 됨).
  - 오른쪽 등받이 위 벽 −3.2 %.
  - 닫히지 않은 mesh는 옛 규칙만 적용됩니다.
  - reach 0.03과 floor 0.15는 sweep 없이 정해졌습니다(WL146E).
- **대체 가능성:** 닫힌 mesh의 inside 판정은 길이 없이 가능합니다(교차 횟수). room과 thing의 구분은 길이가 아닌 규칙으로 이미 바뀌었습니다. 열린 mesh에는 inside가 정의되지 않습니다.
- **판정:** 부분적으로 해결됨.
  - D2: 현 code에서 AROUND와 reach에 대한 민감도(LR3, Dining Room).
  - 기각 조건: box 규칙 아래에서 AROUND를 바꿔도 covered 비율과 image가 같으면 대체할 가치가 없습니다.

### C-B. Sky 및 Chain Smoothing

- **확인:** 제안된 Wiener shrinkage가 현행 식입니다.
  - sky: `max(0, 1 − far²·v / square)`
  - chain: `1 − threshold²·noise / signal` (3×3 node 평균)
  - far = 1은 경험적 Wiener 계수 그대로이고, 2(block)와 1.5(chain)는 noise 분산을 더 크게 본 것입니다.
- **대체 가능성:** 통계적 유의성 기준(universal threshold)은 현 값보다 큰 배수를 요구합니다. 더 매끄러워지고 실제 고주파(그림자 경계)를 잃을 위험이 커집니다. node 사이 noise 상관도 고려되지 않았습니다.
- **판정:** 형식은 이미 해결됨, 배수는 유지가 타당. 빈 증거는 두 번째 sky scene과 caustic scene에서의 확인입니다(D2).

### C-C. Response의 1 % 및 2 % 기준

- **확인:** "sampling noise에서 골랐다"는 기록은 없습니다. WL148이 값을 정한 뒤 operator 두 개에서 "버린 것이 대부분 noise"임을 확인했을 뿐입니다.
- **대체 가능성:** compile 때 두 half로 noise floor를 추정해 절단하는 것은 가능합니다. 그러면 state 크기가 compile 표본 수에 따라 달라지고, 표본 수라는 noise/time 값이 bias/size 값이 됩니다.
- **판정:** 유지가 타당(의미 있는 상대 오차, 모든 scene에 한 값). 자동 추정은 예상 효용 낮음. 빈 증거는 0.5 %와 2 %를 나란히 둔 표 한 줄입니다(D2).

### C-D. Path Depth

- **확인:** default composition에는 order 수가 없습니다(고차는 learned Global). 16과 8은 학습 target, reference, 진단 arm의 값입니다. `coflo/`에 있는 것은 chain event 8, glass 통과 8, generator 옆 2, camera delta 8, 내부 hit 64입니다.
- **대체 가능성:**
  - Russian roulette는 dielectric 내부에 이미 구현돼 있습니다(bias 없음, ledger 기록). class default는 꺼짐이고 Playground와 glass driver가 0.1로 켭니다.
  - 수축률 기반 종료는 target 생성의 depth에만 해당합니다. 새 허용 오차가 하나 생깁니다.
- **판정:** 유지가 타당. 빈 증거는 scene별 "마지막 order 너머의 빛 비율"입니다(D1 또는 D2).

### C-E. Position Encoding

- **확인:** octave 10은 driver 설정입니다. 입력은 patch 중심의 현재 world 위치를 scene 반폭으로 나눈 값입니다.
- **이력:**
  - WL140A: octave가 있으면 검증 오차가 0.03~0.14 낮습니다.
  - 같은 worklog: "가장 짧은 octave가 LR3에서 1.3 cm마다 반복"되어 작은 이동이 본 적 없는 위치를 줍니다. BMW27에서 차를 1 % 옮기면 patch의 절반이 c·a를 잃었고, octave를 고정하면 하나도 잃지 않았습니다.
  - WL140B: 1,500 placement 학습으로 범위 안에서는 해소됐습니다.
- **제 산술:** LR3 반폭은 약 3.3 m이고 patch는 약 0.25 m입니다. 인접 patch 중심을 구별하는 데 필요한 주기(약 0.5 m)보다 짧은 octave가 10개 중 6개입니다. BMW27은 부품 간격이 반폭의 1/1000이라 10개가 필요합니다. 필요한 대역은 "scene의 최소 patch 간격"에서 유도할 수 있습니다.
- **인접 가설:** 낮은 대역은 현재 위치, 높은 대역은 object에 고정된 위치로 나눠 학습하는 형태는 시도되지 않았습니다. WL160B의 label은 위치 전체를 load 시점으로 바꿨고, WL140A의 "held"는 재학습 없는 진단이었습니다. BMW27에서 label 13.6 %, relative 9.8 %, 현행 6.8 %였으므로 fidelity 위험은 같습니다.
- **판정:** 추가 검증 후 판단(재학습 필요, D4). D2로는 기존 weights에서 상위 octave를 고정했을 때의 오차와 재생성 비율을 볼 수 있습니다.

### C-F. Placement Distribution

- **확인:** scene마다 축별 균일 box입니다(BMW27 x ±1.0, z ±0.6, 회전 ±25°. Spaceship ±1, 높이 0~0.6, 회전 ±180°). 1,500개 학습, 8개 held.
- **이력:** 범위 밖에서는 오차가 커집니다(BMW27 1/4 길이 11 %, 1/2 길이 35 %). WL160A에서 바닥 전체로 넓히자 현 generator는 원래 좋던 곳에서 3~4배 나빠졌습니다(정지 21.0 % 대 4.8 %).
- **대체 가능성:** edit domain은 user나 asset이 정하는 값이고, 넓히면 같은 capacity에서 fidelity를 잃습니다. 자동으로 정할 수 있는 값이 아닙니다. domain 안의 표본화(low-discrepancy)는 상수 없이 바꿀 수 있지만 이득의 근거가 없습니다. 표본이 충돌 없는 배치인지 검사하는지는 확인하지 못했습니다.
- **판정:** 예상 효용 낮음. domain은 scene별로 명시하고 유지. 빈 증거는 seed 둘 이상과 범위 안팎의 분리입니다(D3+D4).

### C-G. Reconstructor 64 spp

- **확인:**
  - MOST=64는 기본 filter 적용의 spp 상한입니다.
  - network는 4 spp까지만 학습됐고 그 이상은 4로 알려 줍니다.
  - by-samples network는 W×H×spp ≤ 2²⁴ 조건이 더 있습니다(1280×720에서 18 spp).
  - network 파일은 Dining Room 하나뿐이라 다른 scene은 기본이 filter 없음입니다.
- **대체 가능성:** bias 추정에는 reference가 필요합니다. noise 추정만으로 혼합 비율을 정하면 손 값이 하나 더 생깁니다.
- **판정:** 유지가 타당, 예상 효용 낮음. transport 밖의 항목이고, 방어할 지점은 64가 아니라 "scene당 network 하나"입니다.

### C-H. 휴리스틱 전수 분류

분류 번호는 지시문의 것입니다.

| 번호 | 의미 |
|---|---|
| 1 | 물리적 유도 |
| 2 | 다른 discretization에서 파생 |
| 3 | 수치 안정성 |
| 4 | Quality/Resource budget |
| 5 | 의미 있는 근사 오차 기준 |
| 6 | 경험적 결정 |
| 7 | Scene/Material 예외 |
| 8 | 제거됐거나 미사용 |

| 항목 (heuristics.md 절) | 현행 값 | 분류 | 근거와 대체 가능성 |
|---|---|---|---|
| 3.1 `PRICE` | 4e-5 | 4 | 현재는 손 값. budget에서 도출 가능 (B2). BMW27은 memory 때문에 4e-4로 그림 |
| 3.1 `HOLDS` | 230 | 6 | 한 scene, 한 card의 frame time fit. 유지하되 card 의존임을 명시 |
| 3.1 nominal area | 최소 patch size² | 2 | budget 방식에서는 상쇄됨 |
| 3.1 `STEPS`, `HATS` | 0.02~0.32, 1~4 | 5, 2 | 허용 오차 사다리와 bin 세분. 유지 |
| 3.1 `most` | 800 | 6 | 비용 교차점 측정(약 750). 유지 |
| (목록에 없음) `KEPT` | 2²⁹ byte | 4 | memory 상한 |
| 3.2 patch size | 0.25 / 0.2 / 0.8 | 4, 7 | scene별 값. 규칙 하나가 없음 (B4) |
| 3.2 surface budget | 4,096 / 256 | 4, 7 | heuristics §6의 "두 값만 다르다"에서 빠져 있음 |
| 3.3 `AtlasOptions` | 숫자 18, switch 2 | 6 | ablation 없음. plan 문서에 초안 |
| 3.3 Lego `min_fraction` | 0.02 | 7 | experiment driver의 override |
| 3.4 tolerance (token) | 0.1 | 6 | 물리적 의미 없음. sweep 있음. 유지 (B3) |
| 3.4 tolerance (turn) | 0.1 (chord) | 5 | 기하적 의미 있음. docstring은 radian이라고 적음 |
| 3.5 bin, node | 4×16, 7×7, 5×11 | 6 | 모든 scene 공통 해상도. 반/두 배 표가 없음 |
| 3.6 `reach` | 0.03 | 2 | node 간격의 0.18. sweep 없음 |
| 3.6 `AROUND` | 2 | 6 | box 규칙으로 범위가 줄어듦. 문서 서술은 옛 상태 (C-A) |
| 3.6 `floor` | 0.15 | 3 | 노출이 작은 node의 보호 |
| 3.6 `grid`, `scout`, `LIFT` | 48, 12, 1e-3 | 4, 4, 3 | 표본 밀도와 guard |
| (없음) exposure 방향 | 16방향, 35°·60° | 6 | 목록에 없음 |
| 3.7 `SMOOTH`, `BEND` | 0.15, 0.6 rad | 6 | crease angle과 같은 종류 |
| 3.7 `TOUCH`, `JOIN_OFFSET` | 0.05, 0.02 | 2 | node 간격 단위 |
| 3.7 `ROUNDS` | 2 | 6 | bench 하나. 유지 (B6) |
| 3.7 `COVER`, frame tolerance | 0.3, 0.05 | 6 | |
| (없음) borders·readout 기타 | LEAST 0.1, SMALL 0.02, PLACES 32, MANY 32, 1e-3, 1e-6 | 3, 4 | 목록에 없음 |
| 3.8 `FAR`, chain threshold | 1, 1, 2σ; 1.5σ | 5 | 형식은 Wiener shrinkage. 유지 (C-B) |
| 3.8 sun `share` | 0.1 % | 6 | sky map이 있을 때만 |
| 3.9 `reduce`, `tolerance` | 1 %, 2 % | 5 | 유지 (C-C). 출처 서술은 근거 없음 |
| 3.9 media | 0.5 %, 0.1 % | 5 | compiled medium에만 |
| 3.10 generator 크기 | 128, 3, 16, 24, 16 | 6 | ablation 없음 (B8) |
| 3.10 octaves | 10 (driver) | 6 | 최소 patch 간격에서 유도 가능 (C-E) |
| 3.11 Adam, clip, warm-up | 1e-3→1e-5, 10, 300 | 6 | 명시만 하면 됨 |
| 3.11 loss `floor` | 0.05 | 3 | 어두운 patch 보호 |
| 3.11 normaliser | prediction | 6 | 근거 있음 (WL140A: target noise에 bias 없는 형태) |
| 3.11 `shares` | (0.95, 8) | 6 | record당 4 step과 만나 coverage가 절반이 됨 (A7) |
| 3.11 step, placement 수 | 6,000 / 1,500 / 4 | 6 | |
| 3.11 placement 범위 | scene별 box | 7, 4 | edit domain (C-F) |
| 3.12 order 수 | 16 / 8 | 7 | protocol 값. `coflo_total`에는 없음 |
| 3.12 chain 길이 | 8, +8, 2, 64 | 6 | 절단. 유지 (C-D) |
| 3.13 Reconstructor filter | 3 pass, 5×5, 1·2·4 | 6 | |
| 3.13 `MOST`, `TAUGHT` | 64, 4 | 6 | 유지 (C-G) |
| 3.13 scene당 network | Dining Room만 | 7 | |
| 3.14 `COARSE` | 4 | 6, 7 | 근거 없는 수 (B5) |
| 3.15 flux-only | (수 없음) | 7 | 3.1 규칙을 건너뜀 (B5) |
| §4 source point, pass | 2²¹, 36, 16; 64 / 8 | 4 | 2²¹ 상한은 sky map이 있을 때만 |
| §4 sky ray | 64, 4, 1; 32×16; suns 4/2 | 4 | |
| §4 `open` | 2 % | 3 | 추정의 bias 방지 |
| §4 chain 시작점 | 2²², 4 | 4 | Spaceship driver는 2²⁰ |
| §4 `COAT`, `CONE` | 2 %, 22.5° | 6 | 22.5°는 azimuth bin 폭과 같은 값이지만 bin 수에서 계산되지 않는 상수 |
| §4 16 segment, 16 ray | 16, 16 | 6 | noise가 아니라 bias. 분류가 틀림 (B7) |
| (없음) cluster 방향, patch 상한 | 16×16, 2¹⁵ | 6, 4 | |
| §5 link, camera 기준 | eps 1, `min_lobe` bin | 2 | 유지. 문서가 말하는 대로 강점 |
| §5 grid 배수 | 36, 6, 12 | 2 | |
| §5 guard, launch 크기 | EPS, WELD, LANES 등 | 3, 4 | |
| (없음) medium lattice, `BENDS`, `LIT_SHARE` 등 | 여러 값 | 6 | 목록에 없음 |
| `small` | (없음) | 8 | renderer에서 제거됨. WL160B script는 현 code에서 돌지 않음 |
| atlas `line_fit` | (없음) | 8 | WL141B에서 제거 |
| WL149의 재사용 규칙 | (없음) | 8 | WL149A 규칙으로 대체 |
| `persistent_generator.py` | 파일만 있음 | 8 | WL145에서 부적합 판정. default 경로에서 쓰이지 않음 |
| generator `sight` | default 0 | 8 | 현 scene weights는 쓰지 않음 |

---

## D. Dependency & Conflict

### 중복

- **A1과 B3:** 같은 대상(c·a 재생성)입니다. A1이 성립하면 tolerance 0.1 자체가 없어집니다. 둘이 다투는 frame time은 1.5 ms 이하입니다.
- **A4와 A7:** "다음 surface 영향"을 넣는 장치가 같습니다.
- **A5와 A8:** 증분 갱신의 유효한 부분은 source 쪽이고 그것이 A8입니다.
- **A3와 B4:** 둘 다 공간 해상도 배분입니다. WL161B에서는 균일 세분화가 선택 세분화와 비슷했습니다.
- **B1, B2, B5:** flux-only 예외는 3.1 규칙을 건너뛰는 것입니다. 읽히지 않는 patch의 오차를 세는 B1식 정의가 있으면 예외가 규칙 안으로 들어갑니다. 다만 heuristics 3.15의 "그 patch에 10배 price"(30.4 ms 대 예외 30.0 ms)는 새 손 값입니다.

### 충돌

- B2의 budget 방식 λ와 local edit 안정성: asset 추가가 기존 patch의 form을 바꿉니다.
- A3의 빛 기반 해상도와 "setup에서 정하는 것은 물체 자신의 형태에서"라는 규칙, 그리고 보존 buffer.
- B7의 frame별 재표본화와 같은 난수 결정, standing link 보존.
- B3의 빛 가중 기준과 relighting 유효성.
- B5의 다음 receiver 기준(pose 의존)과 setup 한 번의 state layout.
- B4의 재분할과 학습된 generator 전부, join, WL141B의 경계 규칙.
- C-C의 noise 적응 절단과 state layout의 재현성.

### 기존 실패와 사실상 동일

| 제안 | 같은 접근의 기록 |
|---|---|
| A5 | WL161A KeptLight |
| B3의 Jacobian·oracle 선택 | WL149A |
| B4의 greedy 오차 분할 | WL129 A1 |
| A1에서 네 factor를 모두 고정하는 변형 | WL160 RelayBody, `carried` |
| A1 후보 A (c만 유지) | 현행이 사실상 그 상태 |

### 하나의 변경 또는 측정으로 여러 항목이 풀리는 경우

- `_take_sky` gate 정리(A8): StandingLight, KeptRays, stream, 2²¹ point 상한, chain patch ray 생략이 함께 풀립니다.
- 기존 weights의 factor 분석 한 번(D1): A1의 부분공간, B8의 유효 rank, A7의 bottleneck 가설, B3의 BMW27 차이 원인을 함께 봅니다.
- pillar scene의 2×2 측정(B5): 3.14와 3.15의 "두 번째 scene" 증거를 함께 채웁니다.
- 현 partition에서 armrest 재측정: B1, B2, C10의 확인 불가 항목을 함께 답합니다.

### 선행 검증이 필요한 관계

- A1: 부분공간 진단이 모든 재학습보다 먼저입니다.
- B5: 2×2 측정이 오차 기준 설계보다 먼저입니다.
- A3: 균일 대 oracle 비교가 적응 설계보다 먼저입니다.
- A7: 오차의 집합별 분해가 중요도 변경보다 먼저입니다.

### 성능 개선과 Architecture Contribution의 구분

| 구분 | 후보 |
|---|---|
| Runtime Optimization (formulation 불변) | A6, A8, A2 (memory), A5 |
| Learned Global Factor의 선택적 갱신 | A1, B3, C-E |
| Representation·Fidelity | A3, A4, A7, B1, B5, B8 |
| 논문에서 상수 방어 | B2, B4, B6, B7, C-A~C-H |

A8과 A6으로 frame time이 줄어도 factor 재사용에 대한 주장은 달라지지 않습니다. 두 줄은 따로 보고해야 합니다.

### "추가 비용 대비 광수송 오차 감소량"이라는 공통 원칙

- **묶을 수 있는 범위:** state의 방향 form, link 세분화, patch·state 공간 해상도.
  - 셋 다 오차를 "다음 state의 틀린 (patch, bin) 칸에 떨어지는 flux"로 잴 수 있습니다.
  - 빛과 무관하게 operator와 기하에서 계산됩니다.
  - §5의 link 규칙(한 bin 이하)과 3.1의 strayed(다른 bin으로 나가는 비율)가 이미 같은 자입니다.
  - COARSE와 flux-only가 이 둘을 동시에 건드린다는 점이 B5의 핵심입니다.
- **묶기 부적절한 범위:**
  - Factor 재생성: 오차가 learned 출력의 편차라 물리 단위가 없습니다. relighting에도 유효해야 하므로 현재 빛으로 가중할 수 없습니다. 영향 범위도 3차 이상 빛에 한정되며 그 비중이 scene마다 다릅니다(BMW27 picture의 0.1 %에서 pillar scene의 12~18 %).
  - Ray 할당: 분산은 평균과 Reconstructor로 줄지만 bias는 남습니다. 같은 단위로 합치려면 시간 가중이 필요합니다.
- **제약:** setup에서 정하거나 cache로 남는 결정은 빛과 무관한 오차만 쓸 수 있습니다. "현재 image의 오차"를 공통 화폐로 쓰는 통합은 성립하지 않습니다.

---

## E. Decision Table

증거 등급은 이번에 수행한 D0 다음에 필요한 것입니다.

### Part A

| Candidate | Current Implementation | Remaining Problem | Expected Benefit | Fidelity Risk | Reuse Impact | Required Evidence | Falsification Condition | Verdict |
|---|---|---|---|---|---|---|---|---|
| A1 Factor Decomposition | Q·P 항상 새로, c·a는 tolerance 0.1 | 회전 시 a 100 % 재생성 | frame ≤1.5 ms, 재사용 주장 | 고정 16차원 basis (BMW27 인접 실험 열세) | c·a 100 % 재사용 | D1/D2, 이후 D4 | a_old P' 잔차가 현행 reuse 편차보다 큼 | Architecture 변경 필요 (진단 선행) |
| A2 Dense Matrix | FP32 P×P 둘, generator 있을 때만 | BMW27 2.52 GB, 상한 8.59 GB | memory만 | F 값 변화 시 재학습 | 없음 | D1, D2 | 연산 수 ≥ P², 또는 peak의 한계 항이 아님 | 추가 검증 후 (memory 한정) |
| A3 Adaptive Spatial State | lattice 고정, patch 단위 | 국소 해상도 부족 (oracle +1.1 dB, 2/4 scene) | oracle 상한 이하 | layout 변동, generator 연결 미정 | buffer·batching에 불리 | D2 | 균일 세분화가 같은 시간에 같은 오차 | Architecture 변경 필요, 근거 부족 |
| A4 Spatial-Angular Correlation | marginal 감독, joint 항은 측정 후 제외 | joint 오차 미측정 (140E) | 근거리 전달에 한정 | noise가 신호의 5배 | 없음 | D2, 이후 D3+D4 | marginal 보존 치환의 하류 차이 < target half 차이 | 예상 효용 낮음 |
| A5 Incremental Update | source 쪽은 차이만 응답 | composition은 전부 다시 | 상한 1.4 / 0.6 ms (탐색 전) | 없음 (정확) | 없음 | D0 | 이미 충족 (WL161A) | 기존 증거로 반증 |
| A6 GPU Execution | stream, NVRTC, OptiX 8 적용 | host 0.6~0.9 ms, launch 약 200, LR3 update 9.6 ms | 미측정 | 없음 | 없음 | D2 | idle이 반복 오차 안 | 부분적으로 해결됨 |
| A7 학습 중요도 | 95 % + 8 group, record당 4 step | ship 23.3 % (bright floor), 원인 미상 | 미상 (image 0.93~2.25 %) | 어두운 patch 가중 시 noise bias | 없음 | D1, 이후 D4 | 오차가 95 % 집합 안에도 같은 크기 | 근거 부족 |
| A8 Source Cache | `_take_sky` gate에 9가지 | LR3 source 35.6 ms | 비공식 34.8→20.4 ms | cell 단위 그림자 미확인 | 보존 범위 확대 | D2 | 남는 시간이 움직이는 patch 재질의에 귀속 | 직접 적용 가능 |

### Part B

| Candidate | Current Implementation | Remaining Problem | Expected Benefit | Fidelity Risk | Reuse Impact | Required Evidence | Falsification Condition | Verdict |
|---|---|---|---|---|---|---|---|---|
| B1 오차 정의 | 균일광 평균 × 면적 | 작은 patch의 국소 오차 | armrest류 결함 | 국소 상한은 새 손 값 | 없음 (setup) | D2 | 현 partition에서 결함 없음, 또는 순위 동일 | 추가 검증 후 |
| B2 R-D Calibration | D + λC, 손 값 λ | price·HOLDS가 한 scene 기준 | memory에 맞는 λ 자동 | asset 추가 시 form 변동 | weights가 form에 묶임 | D1 | 한 계수로 두 scene 설명 불가 | 부분적으로 해결됨 |
| B3 Sensitivity Reuse | token 거리 0.1, 누적 없음 | 큰 scene에서 비용 (7.5 대 4.7 %) | oracle 대비 7~12 % 이하 | 빛 가중 시 relighting | 없음 | D2 | oracle과 현행이 noise 안 | 기존 증거로 반증 (작은 room) |
| B4 Error-driven Partition | atlas 규칙 + scene별 size | size 규칙 없음 | 미상 | 전 generator 재학습 | identity 유지 조건 | D2 (yardstick) | atlas가 최소화 결과 범위 안 | 기존 증거로 반증 (WL129) |
| B5 Chain Surface | flux-only, COARSE 4 | 고간접광 scene 미검증 | 미상 (예외 제거 시 약 +10 ms) | 방향 정보 소실 | generator 입력 변화 | D2 | 정밀한 쪽이 reference에 더 가깝고 해당 영역에 집중 | 근거 부족 |
| B6 Boundary | 대응은 setup, 평균 2 round | 작은 부분의 jump 잔존 | 작음 | projection은 음수 가능 | 이미 재사용 | D2 (CPU) | 1 round보다 오차가 낮지 않음 | 예상 효용 낮음 |
| B7 Sampling | MC는 층화·배분 적용, 기하는 고정 16 | 고정 pattern bias 미측정 | 미상 | F 변화 | 재표본화는 재사용 무효 | D2 | 16과 기준의 차이가 seed 차이 안 | 근거 부족 (고정 쪽) |
| B8 Rank | response는 1 % 절단, generator는 고정 | generator ablation 없음 | 미상 | rank 변경은 재학습 | 없음 | D1, 이후 D4 | 유효 rank < 24 | 근거 부족 (generator) |

### Part C

| Candidate | Current Implementation | Remaining Problem | Expected Benefit | Fidelity Risk | Reuse Impact | Required Evidence | Falsification Condition | Verdict |
|---|---|---|---|---|---|---|---|---|
| C-A Exposure | box 규칙 (WL158B/F) | AROUND 잔존, 좌석 아래, 열린 mesh | LR3 국소 | 접촉 시 switch | 없음 | D2 | AROUND 변경에 무반응 | 부분적으로 해결됨 |
| C-B Smoothing | 경험적 Wiener 계수 | 배수가 한 scene 기준 | 작음 | 큰 배수는 고주파 손실 | 없음 | D2 | 두 번째 scene에서 같은 배수가 성립 | 이미 해결됨 (형식) |
| C-C 1 %·2 % | 상대 절단 | 출처 서술 근거 없음 | 작음 | layout이 표본 수에 의존 | 없음 | D2 | 0.5~2 %에서 image 불변 | 예상 효용 낮음 (유지) |
| C-D Depth | composition에 order 없음 | 너머의 빛 비율 미기록 | 작음 | 절단 bias | 없음 | D1/D2 | – | 예상 효용 낮음 (유지) |
| C-E Position Encoding | world 위치 10 octave | edit 민감도 (측정됨) | 재생성 비율 감소 | BMW27 열세 전례 | c·a 재사용 증가 | D2, 이후 D4 | 상위 octave 고정 시 오차 증가 | 추가 검증 후 |
| C-F Placement | scene별 box | 범위 밖 오차 | 작음 | 넓히면 3~4배 악화 | 없음 | D3+D4 | – | 예상 효용 낮음 |
| C-G Reconstructor | 64 spp 상한, 4 spp 학습 | scene당 network | 작음 | 높은 spp의 과평활 | 없음 | D4 | – | 예상 효용 낮음 (유지) |
| C-H 기타 | 분류표 | 문서와 code 불일치 다수 | – | – | – | – | – | 분류표 참조 |

---

## COMPLETION CONDITION 답변

**1. 외부 검토의 전제 중 맞는 것과 틀린 것**

- 맞는 것: code 사실 대부분. generator 의존성, reuse 규칙, dense matrix, loss 설정, StepShares, R-D 형식, environment gate, chain 예외, 고정 표본.
- 틀린 것:
  - WL160A의 같은 조건 비교(현 generator가 더 나쁨).
  - WL161A 이득에 대한 sparse recomposition의 기여(0).
  - armrest와 LR3 stage 수치의 출처.
  - chain 예외가 "일부" surface라는 것.
  - octave와 shares가 `coflo/` 값이라는 것.
  - joint 미감독을 학습 경로 전체로 일반화한 것.
- 이번 보고에서 추가로 확인한 것: Wiener shrinkage, response rank 선택, 경계 구조 사전 계산, source 쪽 증분은 이미 구현돼 있습니다.

**2. Formulation을 보존하면서 제거할 수 있는 구조적 비용**

- Environment gate에 묶인 source cache(A8). LR3 source 35.6 ms가 대상이고, 비공식 시도에서 34.8 → 20.4 ms였습니다.
- 두 P×P matrix의 memory(A2). BMW27에서 2.52 GB입니다.
- Host와 launch overhead(A6): host 0.6~0.9 ms, 조사되지 않은 LR3 update 9.6 ms.
- State composition 자체(coupling 2회, response 3회)는 제거 대상이 아닙니다. 본질 비용입니다.

**3. 지금 재사용하지 못하지만 재사용 가능한 성분**

- Environment 없는 scene의 서 있는 source light와 그 ray (수학적 의존 없음).
- 광원 밝기만 바뀔 때의 visibility (현재 전부 다시).
- 회전한 물체의 a는 가설 단계입니다(A1). c는 이미 사실상 재사용됩니다.
- Q·P와 token은 재사용 대상이 아닙니다. 작고, scene 전체에 의존합니다.

**4. Hand-written Value의 대체 가치**

- 대체 가치가 있는 것:
  - `PRICE`: memory budget에서 도출.
  - `COARSE`: 측정으로 1 또는 유지.
  - octave 수: 최소 patch 간격에서 유도.
  - `AROUND`의 남은 용도.
  - scene별 patch size: 규칙 하나로.
- 유지가 타당한 것:
  - 1 %/2 %, σ 배수, tolerance 0.1, `ROUNDS` 2, depth 상수, bin·node 해상도, 학습 schedule, `MOST` 64.
  - §5의 bin 유도 규칙.
- 값보다 분류를 고칠 것: 16 segment·16 ray는 bias입니다.

**5. 기존 실패와 구별되는 새 가설**

- c·a는 고정 token, Q·P는 현재 token (A1).
- Coupling을 통과한 뒤의 감독 (A4, A7).
- 밝기 변경 시 visibility와 radiance의 분리 (A8).
- 낮은 대역은 현재 위치, 높은 대역은 object 고정인 position encoding (C-E, WL160B와 인접).
- 매끄러운 영역 단위의 form 일치 (B1, analytic surface 규칙의 확장).

**6. 추가 학습 없이 반증할 수 있는 후보와 그렇지 않은 후보**

- 학습 없이(D1/D2): A1 진단, A2, A3, A4의 치환 진단, A6, A8, B1, B2, B3, B5, B6, B7, B8의 spectrum, C-A, C-B, C-C, C-D.
- 새 학습 또는 Architecture 변경 필요: A1 본체, A3 본체, A4와 A7의 수정, B4, B8의 rank 변경, C-E, C-F, C-G.

**7. 투자 전에 폐기할 수 있는 후보**

- A5 (State Composition의 증분 갱신).
- B3의 선택 기준 정교화 (작은 room 기준. 큰 scene은 D2 하나로 확정 가능).
- A1 후보 A (c만 유지).
- B4의 greedy 기하 오차 partition.
- B5의 "다음 receiver 오차" runtime 기준.
- B6의 projection.
- B7의 frame별 재표본화.
- C-B의 Wiener 대체 (이미 그 형식).
- C-C의 자동 noise floor.
- C-G의 confidence 혼합.
- A2의 runtime 목적.

---

**한계:** 1차와 같습니다. 이번 보고의 산술(BMW27 memory, octave 주기, universal threshold 비교)과 "제 해석"으로 표시한 부분은 기록이 아니라 제 추론입니다. WL133~135는 135B 머리말만, WL129는 판정 표만 읽었습니다.
