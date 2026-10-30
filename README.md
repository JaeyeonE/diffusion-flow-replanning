# Diffusion and Flow: Sampling Budgets and Replanning

Can 태스크에서 Diffusion과 Flow Matching의 생성 횟수, 실행 길이, 성공률을 비교한다.

공식 robomimic을 기반으로 Flow Matching과 공통 평가 코드를 추가한다. 최근 연구에서 관찰한 적은 단계 생성의 효과가 작은 state 기반 정책에서도 나타나는지 살펴보는 수업 프로젝트다.

> **dvkim 작업:** [정책 구현 전달 안내](docs/policy_inference.md). `policy_models/`의 `load_policy`·`generate_actions`를 채우고 `scripts/example_generate.py`로 K=4 예시 출력을 만들어 checkpoint와 함께 전달한다.

### 설치

```bash
git clone --recurse-submodules https://github.com/JaeyeonE/diffusion-flow-replanning.git
cd diffusion-flow-replanning
```

이미 clone했다면 `git submodule update --init --recursive`로 기반 코드를 받는다.

GPU 서버에서는 Python 3.11 기반의 별도 환경을 만든다. 설치 명령과 검증 상태는 [실행 안내](docs/implementation.md#서버-설치)에 정리했다. 설치 후에는 다음과 같이 시작한다.

```bash
source .venv/bin/activate
mkdir -p runs videos checkpoints
python -m unittest discover -s tests -v
```

### 파일 구조

```text
diffusion-flow-replanning/
├── policy_study/
│   ├── contracts.py       # 관측·행동·모델 전달 규격
│   ├── adapters.py        # checkpoint를 공통 정책 인터페이스로 연결
│   ├── rollout.py         # 초기 장면·로봇 실행·영상·episode 기록
│   ├── metrics.py         # 학습 seed별 집계와 같은 장면의 조건 비교
│   ├── experiments.py     # JSON 설정을 평가 명령으로 변환
│   └── cli.py             # 데이터 확인·시연 재생·평가 명령
├── policy_models/         # dvkim이 채울 checkpoint loader와 행동 생성
│   ├── diffusion.py       # EMA 로드, DDIM 생성
│   └── flow.py            # EMA 로드, Euler 생성, 학습 loss
├── templates/handoff/     # config·normalization·metadata 전달 템플릿
├── configs/               # checkpoint·K·H·평가 장면 설정
├── scripts/               # 설치·연결 검증·여러 조건 실행·예시 생성(example_generate.py)
├── tests/                 # 인터페이스와 평가 로직 테스트
├── figures/               # 논문 그림과 재생성 코드
├── report/proposal/       # 개인 제안서와 참고문헌
├── docs/                  # 설계·실행 방법·검증 상태
├── vendor/robomimic/       # 공식 v0.5.0 submodule
└── README.md
```

조건 변경은 `configs/`, 정책 추가는 `adapters.py` 또는 외부 plugin, 집계 방식 변경은 `metrics.py`에서 처리한다. simulator 실행은 `rollout.py`가 담당한다.

### 첫 평가

```bash
CAN_DATASET=data/v1.5/can/ph/low_dim_v15.hdf5
python -m policy_study.cli inspect --dataset "$CAN_DATASET" --out runs/dataset.json
python -m policy_study.cli smoke --dataset "$CAN_DATASET" --video videos/demo.mp4 --out runs/smoke.json
python -m policy_study.cli make-bank --dataset "$CAN_DATASET" --count 50 --seed 1001 --split validation --out runs/validation.json
python -m policy_study.cli make-bank --dataset "$CAN_DATASET" --count 50 --seed 2001 --split test --exclude-bank runs/validation.json --out runs/test.json
python -m policy_study.cli evaluate --checkpoint checkpoints/dp_seed0.pth --bank runs/test.json --sampler ddim --steps 4 --action-horizon 8 --out runs/dp_s0_k4_h8.jsonl
```

validation 장면으로 연결을 점검하고, 최종 200,000 update의 EMA checkpoint를 test 장면에서 평가한다. Flow는 `evaluate`에 `--plugin module:factory`와 `--sampler euler`를 지정한다. adapter는 jyheo가 `policy_models.flow`를 감싸 작성하고, checkpoint는 dvkim이 전달한다. [전달 규격](docs/implementation.md#dvkim이-전달할-것)

### 여러 조건 실행

`configs/can_eval.json`에서 checkpoint 경로와 Flow plugin을 실제 파일에 맞춘다. 기본 계획은 두 방법, 학습 seed 3개, K 6개, H=8의 **36개 조건**이다. 조건당 초기 장면이 50개면 1,800 episode다.

```bash
# 설정과 실행할 조건 확인
python scripts/run_experiments.py --config configs/can_eval.json

# 준비한 조건을 순서대로 평가
python scripts/run_experiments.py --config configs/can_eval.json --execute
```

H 비교는 설정 파일을 복사해 K를 `[4, 16]`, H를 `[2]`로 바꾸고 별도 출력 경로를 사용한다. 기본 H=8 결과와 비교하면 추가 평가량은 600 episode다. Flow의 RK4 보조 비교에서는 `steps`가 적분 횟수이고 실제 모델 호출은 보통 그 네 배다. 모든 결과에는 실제 NFE를 기록한다. [실험 계획](docs/experiments.md)

### 결과 확인

```bash
python -m policy_study.cli summarize runs/dp_s0_k4_h8.jsonl
python -m policy_study.cli compare --a runs/dp_s0_k4_h8.jsonl --b runs/dp_s0_k100_h8.jsonl
```

각 평가의 JSONL에는 성공 여부, 실제 제어 횟수, NFE, 생성 시간을 저장한다. `.meta.json`에는 checkpoint·초기 장면 checksum, sampler 격자, 패키지 버전, 코드 상태를 저장한다. `--video-dir`은 비교 영상을, `--artifact-dir`은 행동과 simulator state를 저장한다.

생성 시간 비교는 영상을 끄고 warmup 후 측정한다. 오류가 있는 조건은 `incomplete`로 표시하며, 학습 seed별 결과를 구분한다. DDIM은 모든 K에서 timestep 99로 시작하도록 정했고, jyheo가 scheduler에 반영한다. [검증 상태와 해석 기준](docs/implementation.md)

### 문서

| 경로 | 내용 |
| --- | --- |
| [docs/policy_inference.md](docs/policy_inference.md) | dvkim 작업 순서·함수 규격·전달 파일 |
| [docs/setup.md](docs/setup.md) | 환경·데이터·구현 연결 |
| [docs/implementation.md](docs/implementation.md) | 실행 명령·모델 전달 규격·검증 상태 |
| [docs/experiments.md](docs/experiments.md) | 비교 조건·지표·평가 기준 |
| [configs/README.md](configs/README.md) | JSON 설정·H 비교·동일 NFE의 RK4 비교 |
| [figures/README.md](figures/README.md) | Figure 1–3, 캡션·기호·재생성 방법 |
| [report/proposal/README.md](report/proposal/README.md) | 개인 제안서·LaTeX 원문·Overleaf ZIP |

### 검증 상태

모델 전달 템플릿과 예제 CLI를 포함한 로컬 테스트 48개를 통과했다.

로컬과 GPU 서버에서 44개 테스트를 통과했다. Can 시연 118 step을 새 환경에서 두 번 재생해 모두 성공했고, 반복 사이 state·관측 차이는 0이었다. validation/test 초기 장면은 각각 50개이며 서로 겹치지 않는다. 임의 초기 가중치로 공식 Diffusion checkpoint 저장·복원과 NFE 계측도 확인했다. 학습된 정책의 성공률은 dvkim의 checkpoint로 본평가할 때 수집한다. [검증 내용과 원본 시연 경로 차이](docs/implementation.md#검증-상태)

### 역할

| 담당 | 범위 | 산출물 |
| --- | --- | --- |
| dvkim (`davinkim03`) | Diffusion·Flow 학습, `policy_models` loader·행동 생성, Flow Euler sampler | checkpoint 6개와 handoff 파일, 학습 곡선 |
| jyheo | 평가 adapter, DDIM scheduler 격자, Can 환경·rollout, 재계획 비교, 지표·실패 분석 | episode 기록, 성공률·시간 그래프, 비교 영상 |
| 공동 | 데이터·학습량 확정, 결과 해석 | 재현 설정, 보고서 |

### 작업 방법

`main`에서 작업 브랜치를 만들고 PR로 합친다. 정책 작업은 `policy/`, 평가 작업은 `eval/` 접두어를 사용한다. 공통 설정을 바꾸면 이유와 영향을 PR에 적는다. 데이터, checkpoint, 영상은 서버에 두고 경로와 실험 ID를 기록한다.

계획과 결과는 [공용 Notion](https://app.notion.com/p/3fdd0a6df1db8079afe4d8b8b2fdf2d7)에 정리한다.

### 참고

- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- [When One Step Is Enough](https://arxiv.org/abs/2610.30735)
- [Coupling Execution Horizon and Sampling Depth](https://arxiv.org/abs/2610.32102)

기반 코드의 저작권과 사용 조건은 [robomimic LICENSE](vendor/robomimic/LICENSE)에 따른다.
