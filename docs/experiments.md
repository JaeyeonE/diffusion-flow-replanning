# 실험 계획

생성 횟수를 줄였을 때 성공률을 유지할 수 있는 범위가 정책과 실행 길이에 따라 달라지는지 확인한다.

### 기본 비교

| 항목 | 조건 |
| --- | --- |
| 데이터·환경 | robomimic Can PH, state 입력 |
| 정책 | Diffusion + DDIM, Flow Matching + Euler |
| 학습 | 같은 U-Net 규모·데이터 분할·batch·update 수, 각 3 seed |
| 생성 횟수 K | 1, 4, 8, 16, 50 |
| 길이 | 관측 2, 예측 16, 실행 H=8 |
| 평가 수 | 2방법 × 3seed × 5개 K × 50회 = 1,500 episode |

학습량은 첫 실행의 속도와 validation을 보고 본평가 전에 고정한다. checkpoint 선택용 초기 장면과 최종 평가 장면을 분리한다. 같은 정책에서 K를 바꿀 때 checkpoint는 유지한다.

DDIM timestep 선택·noise schedule·clipping과 Euler 시간 격자를 기록한다. K=1은 저계산 극한의 진단점이며, 방법별 성능 차이는 sampler를 포함한 구성 전체의 차이로 해석한다.

### 실행 길이 비교

K=4·16과 H=2·8을 교차한다. H=8 결과를 재사용하고 H=2의 600 episode를 추가한다. 전체 최대 규모는 2,100 episode다.

K/H는 제어 행동 한 개당 평균 행동 모델 호출 수다. 관측 처리 비용은 따로 발생하므로 같은 K/H에서도 실제 추론 시간을 측정한다. 짧은 실행 길이와 긴 실행 길이에서 K의 효과가 달라지는지 비교한다.

### 측정

- 성공 수와 전체 유효 episode 수, 학습 seed별 결과.
- 같은 초기 상태의 조건 간 차이와 신뢰구간.
- 전체 행동 생성 시간과 sampler 시간의 중앙값·p95, 실제 NFE.
- 성공까지의 제어 step, 집기·운반·배치·시간 초과의 실패 수.
- 고정 초기 상태의 비교 영상, 원본 로그·checkpoint·config 경로.

시간은 영상 저장을 끄고 GPU 예열·동기화 후 같은 장비에서 측정한다. 시뮬레이터가 추론 동안 멈추는 평가에서는 정책 계산 시간과 시뮬레이션 진행 시간을 분리한다.

### 판정

같은 방법의 K=50을 기준으로 성공률 감소 5%p 이내를 허용 범위로 제안한다. 본평가 전에 확정한다. 차이의 불확실성까지 범위 안에 있어야 성능 유지로 판단한다. 조건당 50회로 판단하기 어려우면 불확실한 결과로 보고한다.

### 최신 연구와의 관계

CleanDiffuser의 sampling 분석은 주로 IDQL·Decision Diffuser의 D4RL 결과다. Can PH에서 Flow가 적은 단계로 충분하다는 보장으로 사용하지 않는다.

2026년 연구는 one-step 효과가 모델 규모·학습 상태에 따라 달라지고, sampling depth와 execution horizon이 상호작용함을 보고한다. 본 프로젝트는 해당 관찰을 작은 state 기반 정책에서 재검증한다.

- [CleanDiffuser, §5.3](https://papers.nips.cc/paper_files/paper/2024/file/9e08a1db869a9646418e3371b24c6ae6-Paper-Datasets_and_Benchmarks_Track.pdf)
- [When One Step Is Enough](https://arxiv.org/abs/2610.30735)
- [Coupling Execution Horizon and Sampling Depth](https://arxiv.org/abs/2610.32102)
