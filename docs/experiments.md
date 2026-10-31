# 실험 계획

생성 횟수를 줄였을 때 성공률을 유지할 수 있는 범위가 정책과 실행 길이에 따라 달라지는지 확인한다.

### 기본 비교

| 항목 | 조건 |
| --- | --- |
| 데이터·환경 | robomimic Can PH, state 입력 |
| 정책 | Diffusion + DDIM, Flow Matching + Euler |
| 학습 | 같은 U-Net 규모·데이터 분할·batch·update 수, 각 3 seed |
| 생성 횟수 K | 1, 4, 8, 16, 50, 100 |
| 길이 | 관측 2, 예측 16, 실행 H=8 |
| 평가 수 | 2방법 × 3seed × 6개 K × 50회 = 1,800 episode |

학습량은 첫 실행의 속도와 validation을 보고 본평가 전에 고정한다. checkpoint 선택용 초기 장면과 최종 평가 장면을 분리한다. 같은 정책에서 K를 바꿀 때 checkpoint는 유지한다.

DDIM timestep 선택·noise schedule·clipping과 Euler 시간 격자를 기록한다. K=1은 저계산 극한의 진단점이며, 방법별 성능 차이는 sampler를 포함한 구성 전체의 차이로 해석한다.

**본평가 전 확인:** diffusers 0.11.1의 기본 DDIM 격자는 `T=100`, `steps_offset=0`에서 K=1이면 `[0]`, K=4이면 `[75, 50, 25, 0]`이다. 순수 noise에서 시작하면서 큰 noise 수준을 건너뛰는 영향이 작은 K의 결과에 섞일 수 있다. dvkim과 timestep 규칙을 먼저 확정하고 모든 K에 같은 규칙을 적용한다. 현재 공식 설정의 결과는 이 격자까지 포함한 기준 구현 결과로 해석한다. [공식 scheduler 코드](https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/schedulers/scheduling_ddim.py)

### 실행 길이 비교

K=4·16과 H=2·8을 교차한다. H=8 결과를 재사용하고 H=2의 600 episode를 추가한다. 기본 비교와 합쳐 2,400 episode다.

K/H는 제어 행동 한 개당 평균 행동 모델 호출 수다. 관측 처리 비용은 따로 발생하므로 같은 K/H에서도 실제 추론 시간을 측정한다. 짧은 실행 길이와 긴 실행 길이에서 K의 효과가 달라지는지 비교한다.

### Flow sampler 비교

Flow checkpoint와 H=8을 고정하고, 같은 NFE에서 Euler와 RK4를 비교한다. NFE는 행동 모델을 실제로 호출한 횟수다.

| NFE | Euler 적분 step | RK4 적분 step |
| --- | --- | --- |
| 4 | 4 | 1 |
| 8 | 8 | 2 |
| 16 | 16 | 4 |

기본 비교의 Euler 결과를 재사용한다. 같은 평가 초기 상태와 noise seed로 RK4를 3개 학습 seed × 3조건 × 50회 실행하면 450 episode가 추가된다. 이 보조 실험까지 포함하면 총 2,850 episode다.

Euler는 step마다 모델을 한 번 호출하므로 생성 계산량을 직접 조절하고 NFE=1도 시험할 수 있다. RK4는 step마다 네 번 호출한다. 따라서 같은 step 수 대신 같은 NFE로 비교하고 실제 지연 시간도 측정한다. Flow Matching 원 논문의 adaptive dopri5 설정과 이번 고정 계산량 실험을 구분한다.

### 측정

- 성공 수와 전체 유효 episode 수, 학습 seed별 결과.
- 같은 초기 상태의 조건 간 차이와 신뢰구간.
- 전체 행동 생성 시간과 sampler 시간의 중앙값·p95, 실제 NFE.
- 성공까지의 제어 step, 집기·운반·배치·시간 초과의 실패 수.
- 고정 초기 상태의 비교 영상, 원본 로그·checkpoint·config 경로.

시간은 영상 저장을 끄고 GPU 예열·동기화 후 같은 장비에서 측정한다. 시뮬레이터가 추론 동안 멈추는 평가에서는 정책 계산 시간과 시뮬레이션 진행 시간을 분리한다.

### 판정

같은 방법의 K=100을 기준으로 성공률 감소 5%p 이내를 허용 범위로 제안한다. 본평가 전에 확정한다. 차이의 불확실성까지 범위 안에 있어야 성능 유지로 판단한다. 조건당 50회로 판단하기 어려우면 불확실한 결과로 보고한다.

평가 도구의 paired bootstrap은 **학습 seed 하나를 고정했을 때 초기 장면에 따른 불확실성**을 요약한다. 3개 학습 seed를 한 표본으로 합치지 않는다. 모든 장면의 성공 여부가 같으면 bootstrap 구간이 0으로 좁아질 수 있지만, 이것만으로 5%p 이내의 동등성을 입증할 수는 없다. seed별 결과와 표본 수를 함께 보고 판정한다. 실행 오류가 있는 조건은 오류 수를 별도로 표시하고 비교를 완료하기 전에 재평가한다.

### 최신 연구와의 관계

CleanDiffuser의 sampling 분석은 주로 IDQL·Decision Diffuser의 D4RL 결과다. Can PH에서 Flow가 적은 단계로 충분하다는 보장으로 사용하지 않는다.

2026년 연구는 one-step 효과가 모델 규모·학습 상태에 따라 달라지고, sampling depth와 execution horizon이 상호작용함을 보고한다. 본 프로젝트는 해당 관찰을 작은 state 기반 정책에서 재검증한다.

- [CleanDiffuser, §5.3](https://papers.nips.cc/paper_files/paper/2024/file/9e08a1db869a9646418e3371b24c6ae6-Paper-Datasets_and_Benchmarks_Track.pdf)
- [When One Step Is Enough](https://arxiv.org/abs/2610.30735)
- [Coupling Execution Horizon and Sampling Depth](https://arxiv.org/abs/2610.32102)
