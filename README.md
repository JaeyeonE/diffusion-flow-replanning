# Diffusion and Flow: Sampling Budgets and Replanning

robomimic Can과 Square·Lift·ToolHang·Transport 태스크에서 Diffusion과 Flow Matching policy의 sampling step K, action horizon H, 성공률을 비교하는 수업 프로젝트다. 공식 robomimic v0.5.0 위에 공통 평가 코드와 모델 handoff 규격을 둔다.

dvkim과 jyheo는 `main`의 공통 코드로 학습과 평가를 진행한다. 추가 task는 [학습과 checkpoint 전달 안내](docs/multitask_training.md)를 따른다.

### 작업 시작

| 담당 | 시작 문서 | 다음 할 일 |
| --- | --- | --- |
| dvkim | [추가 task 학습 안내](docs/multitask_training.md) | Square → Lift → ToolHang → Transport 학습, 각 task checkpoint 6개 전달 |
| jyheo | [jyheo 실행 순서](docs/implementation.md#jyheo-실행-순서) | 공통 handoff adapter로 Can 평가, K·H 비교와 결과 분석 |

### 설치

```bash
git clone --recurse-submodules https://github.com/JaeyeonE/diffusion-flow-replanning.git
cd diffusion-flow-replanning
```

이미 clone했다면 아래 명령으로 공통 코드를 받는다. GPU 서버 환경은 [서버 설치](docs/implementation.md#서버-설치)를 따른다.

```bash
git fetch origin
git switch main
git pull --ff-only origin main
git submodule update --init --recursive
```

### 폴더

| 폴더 | 역할 |
| --- | --- |
| [policy_models/](policy_models/README.md) | Diffusion·Flow checkpoint loader와 action 생성 함수 |
| [policy_study/](policy_study/README.md) | 공통 평가: 규격, adapter, rollout, 지표, CLI |
| [configs/](configs/README.md) | 본평가 조건: checkpoint, K, H, adapter plugin |
| [scripts/](scripts/README.md) | 환경 설치, 예시 생성, checkpoint 연결 점검, 여러 조건 실행 |
| [templates/](templates/README.md) | handoff 파일 템플릿 |
| [tests/](tests/README.md) | 평가 로직과 인터페이스 단위 테스트 |
| [docs/](docs/README.md) | 설계, 실행 명령, 전달 규격, 검증 상태 |
| [figures/](figures/README.md) | 논문 그림과 재생성 코드 |
| [report/](report/README.md) | 개인 제안서 |
| [vendor/](vendor/README.md) | 공식 robomimic v0.5.0 submodule |

### 로컬 산출물

모두 저장소 root 아래에 두며 `.gitignore`에 따라 로컬에만 남는다. 서버 경로와 실험 ID는 PR이나 Notion에 기록한다.

| 경로 | 내용 | 생성 |
| --- | --- | --- |
| `.venv/` | Python 환경 | `scripts/setup_env.sh` |
| `data/v1.5/can/ph/low_dim_v15.hdf5` | Can PH low_dim 데이터 | [서버 설치](docs/implementation.md#서버-설치) |
| `checkpoints/can/{method}_seed{N}/` | `checkpoint.pth`와 handoff 파일 (`method`: `diffusion`, `flow`) | dvkim |
| `runs/` | 초기 장면 bank, episode JSONL, `.meta.json` | `policy_study.cli`, `scripts/run_experiments.py` |
| `videos/` | 시연 재생과 비교 영상 | `smoke --video`, `evaluate --video-dir` |
| `logs/` | 설치 로그와 패키지 목록 | `scripts/setup_env.sh` |

### 테스트

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

테스트별 범위는 [tests/README.md](tests/README.md), 최근 검증 결과는 [검증 상태](docs/implementation.md#검증-상태)에 있다.

### 실행 안내

| 목적 | 문서 |
| --- | --- |
| K=4 예시 입력과 출력 생성 | [실행 순서](docs/policy_inference.md#실행-순서) |
| 데이터 확인, 초기 장면 bank, 단일 평가 | [jyheo 실행 순서](docs/implementation.md#jyheo-실행-순서) |
| 36개 조건 일괄 실행, H·RK4 추가 비교 | [configs/README.md](configs/README.md) |
| 비교 조건과 지표 | [docs/experiments.md](docs/experiments.md) |
| 패키지와 데이터 기준 | [docs/setup.md](docs/setup.md) |

### 협업

`main`을 공통 실행 기준으로 사용한다. 코드 수정은 작업 브랜치에서 진행하고, 검증 후 `main`에 합친다. 학습과 평가에는 사용한 commit을 기록한다. 계획과 결과는 [공용 Notion](https://app.notion.com/p/3fdd0a6df1db8079afe4d8b8b2fdf2d7)에 정리한다.

### 참고

- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- [When One Step Is Enough](https://arxiv.org/abs/2610.30735)
- [Coupling Execution Horizon and Sampling Depth](https://arxiv.org/abs/2610.32102)

기반 코드의 저작권과 사용 조건은 [robomimic LICENSE](vendor/robomimic/LICENSE)에 따른다.
