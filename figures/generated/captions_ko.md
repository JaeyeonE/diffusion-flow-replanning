## Figure1_pipeline

그림 1. 비교 파이프라인. 같은 Can PH 시연 200개와 데이터 분할·정규화·UNet 구조로 두 정책의 가중치를 각각 학습한다. 공통 평가기는 한 번에 한 방법의 checkpoint를 실행한다. 관측 2개로 행동 16개를 만들고 index 1부터 H개를 실행한 뒤 다시 관측한다. 같은 초기 장면에서 K와 H를 바꾸고 성공률·실제 NFE·생성 시간을 학습 seed별로 비교한다. 아래 표는 평가 계획이며, 시간은 영상 저장을 끄고 측정한다.

## Figure2_diffusion

그림 2. Diffusion 정책. 정규화한 행동 A에 noise ε를 섞고, 관측 c와 이산 noise index n을 조건으로 ε를 예측한다. 가운데 UNet 개념도는 시간축의 down/up 경로, skip 연결, FiLM 조건을 보여준다. 생성은 Gaussian noise에서 K번 DDIM 갱신한 뒤 행동 역변환과 실행 구간 선택을 거친다. 수식은 clipping 전 형태이며 실제 clipping은 checkpoint 설정을 따른다. 마지막 갱신은 ᾱ_{n_{K+1}}=1로 두어 예측한 깨끗한 행동을 반환한다(set_alpha_to_one=True). timestep 격자 규칙은 본평가 전에 확정하고 실제 배열을 기록한다.

## Figure3_flow_matching

그림 3. Conditional Flow Matching. 학습에서는 독립적인 noise z와 시연 행동 A를 직선으로 보간하고 목표 속도 A−z를 예측한다. 추론에서는 학습된 속도장을 따라 noise를 행동으로 바꾼다. Euler는 간격 1/K마다 모델을 한 번 호출하므로 NFE=K다. 보조 실험은 같은 Flow checkpoint를 사용해 Euler와 RK4의 NFE를 4·8·16으로 맞춘다. RK4 한 step에는 모델 호출 4회가 들어간다. 속도장과 경로는 개념도다.
