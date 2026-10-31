# 구현 목표

jyheo는 같은 Can 초기 장면에서 Diffusion과 Flow 정책을 실행하고, 생성 횟수 K와 실행 길이 H에 따른 성공·실패·모델 호출 수·추론 시간·영상을 같은 형식으로 저장한다.

### 입력과 출력

- dvkim이 전달할 입력: 학습 checkpoint, 학습 config, 관측·행동 정규화 통계, training seed, dataset checksum과 demo 분할.
- 공통 관측: 현재 시점까지 2개 관측. 첫 시점은 첫 관측을 반복한다.
- 모델 예측: 이전 시점부터 시작하는 16개 행동. 실행은 index 1부터 H개 행동이다.
- 환경 행동: 정규화를 되돌린 robosuite controller 명령. action 차원과 delta/absolute 방식은 dataset metadata와 checkpoint로 검증한다.
- 평가 출력: episode별 초기 상태 ID, 성공 여부, 제어 step, 실제 모델 호출 수, 생성 시간, 실행 config, checkpoint checksum, 선택 영상.

### 완료 기준

1. CPU 단위 검증: observation history, 행동 정렬·queue, 실제 NFE, 오류를 포함한 episode 분모, paired 비교가 맞는다.
2. Can 통합 검증: dataset 읽기, fresh environment에서 같은 초기 상태와 고정 행동을 재생하여 state·관측 일치, 영상 저장.
3. 학습 checkpoint 검증: checkpoint round-trip과 동일 입력 추론, 공식 success 판정까지 rollout.

환경 기능 검증과 학습된 정책 성능을 구분한다. dvkim의 모델 학습은 이 구현의 범위 밖이다.

### 기능 검증 판정

- 가설: 같은 simulator 버전·환경 metadata·초기 상태·seed에서 fresh environment를 만들면 같은 고정 행동이 같은 state와 numeric observation을 만든다.
- 참일 때: 두 replay의 최대 절대 오차가 명시한 tolerance 이하다.
- 거짓일 때: state 또는 관측 오차가 tolerance를 넘는다.
- 판정: 실패하면 공통 초기 상태 비교의 본평가를 진행하기 전에 simulator·controller·관측 처리를 확인한다.
