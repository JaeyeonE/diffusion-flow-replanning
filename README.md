# Diffusion and Flow: Sampling Budgets and Replanning

Diffusion과 Flow Matching으로 action을 생성하고, 생성에 쓰는 계산 횟수와 새 관측을 받는 간격에 따라 성공률과 속도가 어떻게 달라지는지 비교한다. robomimic의 Can, Square, Lift, ToolHang, Transport를 사용한다.

Sampling step `K`는 action 생성의 반복 계산 수, action horizon `H`는 새 관측 전에 실행하는 action 수다. 두 policy는 공식 robomimic v0.5.0을 바탕으로 학습하고 같은 평가 코드로 비교한다.

dvkim과 jyheo는 `main`의 공통 코드로 학습하고 평가한다. 추가 task는 [학습과 checkpoint 전달 안내](docs/multitask_training.md)를 따른다.

### 작업 시작

| 담당 | 시작 문서 | 다음 할 일 |
| --- | --- | --- |
| dvkim | [추가 task 학습 안내](docs/multitask_training.md) | Square → Lift → ToolHang → Transport 학습, 각 task checkpoint 6개 전달 |
| jyheo | [추가 task 평가 안내](docs/multitask_training.md#jyheo-평가) | checkpoint 연결, 같은 초기 장면에서 K별 평가, 결과 분석 |

### 설치

```bash
git clone --recurse-submodules https://github.com/JaeyeonE/diffusion-flow-replanning.git
cd diffusion-flow-replanning
```

이미 clone했다면 아래 명령으로 공통 코드를 받는다. GPU 서버에서는 [서버 설치](docs/implementation.md#서버-설치)를 따른다.

```bash
git fetch origin --prune
git switch main
git pull --ff-only origin main
git submodule update --init --recursive
```

### 폴더

| 폴더 | 역할 |
| --- | --- |
| [policy_models/](policy_models/README.md) | Diffusion·Flow checkpoint loader와 action 생성 함수 |
| [policy_study/](policy_study/README.md) | task 정의, adapter, simulator rollout, 지표 계산 |
| [configs/](configs/README.md) | task별 checkpoint·K·H·seed 평가 설정 |
| [scripts/](scripts/README.md) | 환경 설치, 데이터 준비, 학습, checkpoint export, 평가 실행 |
| [templates/](templates/README.md) | 모델 전달에 쓸 JSON 양식 |
| [tests/](tests/README.md) | 평가 로직과 인터페이스 단위 테스트 |
| [docs/](docs/README.md) | 설계, 실행 명령, 전달 규격, 검증 상태 |
| [figures/](figures/README.md) | 논문 그림과 재생성 코드 |
| [report/](report/README.md) | 개인 제안서 |
| [vendor/](vendor/README.md) | 공식 robomimic v0.5.0 submodule |

### 데이터와 실험 결과

데이터와 실험 결과는 서버의 프로젝트 폴더에 저장한다. 아래 경로는 저장소 root 기준이다. `.gitignore`로 관리하며, 서버 경로와 실험 ID는 Notion에 기록한다.

| 경로 | 내용 | 생성 |
| --- | --- | --- |
| `.venv/` | Python 환경 | `scripts/setup_env.sh` |
| `data/v1.5/{task}/ph/low_dim_v15.hdf5` | task별 PH low_dim 데이터 | [데이터 준비](docs/multitask_training.md#데이터와-실행-환경) |
| `checkpoints/{task}/{method}_seed{N}/` | checkpoint·config·normalization·metadata·예제 파일 | dvkim |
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
| GPU별 task 분담, K=1·4·16과 H=2·8 평가 | [docs/replanning.md](docs/replanning.md) |
| 패키지와 데이터 기준 | [docs/setup.md](docs/setup.md) |

### 협업

학습과 평가는 `main`에서 실행한다. 코드를 수정할 때는 작업 branch를 만들고, 검증 후 `main`에 합친 뒤 삭제한다. 학습과 평가마다 사용한 commit을 기록한다.

dvkim은 checkpoint 폴더와 학습 결과 폴더의 절대 경로를 알려주고 jyheo에게 읽기 권한을 준다. jyheo가 서버에서 config·metadata·log를 확인한다. 계획과 결과는 [공용 Notion](https://app.notion.com/p/3fdd0a6df1db8079afe4d8b8b2fdf2d7)에 정리한다.

### 참고

- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- [When One Step Is Enough](https://arxiv.org/abs/2610.30735)
- [Coupling Execution Horizon and Sampling Depth](https://arxiv.org/abs/2610.32102)

기반 코드의 저작권과 사용 조건은 [robomimic LICENSE](vendor/robomimic/LICENSE)를 따른다.
