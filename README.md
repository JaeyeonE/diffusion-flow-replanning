# Diffusion and Flow: Sampling Budgets and Replanning

Diffusion과 Flow Matching에서 sampling step과 replanning 간격이 성공률과 계산 비용에 미치는 영향을 비교한다. Task는 robomimic의 Can, Square, Lift, ToolHang, Transport다.

- **Sampling step K:** action 한 묶음을 생성할 때 사용하는 반복 계산 수.
- **Action horizon H:** 다음 policy 호출까지 실행하는 action 수.

### 현재 실험

기존 checkpoint로 K=1·4·16, H=2·8을 비교한다. Hawk의 A100 40GB 두 장을 Slurm job 하나로 사용한다. 각 task의 두 H는 같은 GPU에서 평가한다.

| 단계 | 내용 | Episode 수 |
| --- | --- | ---: |
| Validation | 두 H의 action 실행 간격과 NFE 확인 | 180 |
| Reference | H=8 평가 | 4,500 |
| Main | H=2 평가 | 4,500 |

**[Hawk 실행 안내](docs/hawk.md)**에 파일 준비, 환경 확인, job 제출과 분석 방법을 정리했다. Can·Square·Lift·ToolHang과 Transport를 두 worker에 나누고, 소요 시간은 초기 평가의 실측으로 추정한다.

### 설치

```bash
git clone --recurse-submodules https://github.com/JaeyeonE/diffusion-flow-replanning.git
cd diffusion-flow-replanning
```

이미 clone했다면 `main`을 갱신한다. 새 환경은 [서버 설치](docs/implementation.md#서버-설치)를 따른다.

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
| [experiment_tools/](experiment_tools/README.md) | 공통 실험 설정, 서버별 평가 실행과 결과 분석 |
| [configs/](configs/README.md) | task별 checkpoint·K·H·seed 평가 설정 |
| [scripts/](scripts/README.md) | 환경 설치, 데이터 준비, 학습, checkpoint export, 평가 실행 |
| [templates/](templates/README.md) | 모델 전달에 쓸 JSON 양식 |
| [tests/](tests/README.md) | 평가 로직과 인터페이스 단위 테스트 |
| [docs/](docs/README.md) | 설계, 실행 명령, 전달 규격, 검증 상태 |
| [figures/](figures/README.md) | 논문 그림과 재생성 코드 |
| [report/](report/README.md) | 개인 제안서 |
| [vendor/](vendor/README.md) | 공식 robomimic v0.5.0 submodule |

### 데이터와 실험 결과

학습 파일은 서버의 프로젝트 폴더에 저장한다. 아래는 저장소 root 기준 경로다.

| 경로 | 내용 | 생성 |
| --- | --- | --- |
| `.venv/` | Python 환경 | `scripts/setup_env.sh` |
| `data/v1.5/{task}/ph/low_dim_v15.hdf5` | task별 PH low_dim 데이터 | [데이터 준비](docs/multitask_training.md#데이터와-실행-환경) |
| `checkpoints/{task}/{method}_seed{N}/` | checkpoint·config·normalization·metadata·예제 파일 | dvkim |
| `runs/` | 초기 장면 bank, episode JSONL, `.meta.json` | `policy_study.cli`, `scripts/run_experiments.py` |
| `videos/` | 시연 재생과 비교 영상 | `smoke --video`, `evaluate --video-dir` |
| `logs/` | 설치 로그와 패키지 목록 | `scripts/setup_env.sh` |

Hawk 실험 결과는 config의 `experiment_dir` 아래 `worker0/`, `worker1/`에 저장한다. Checkpoint와 초기 scene은 원본 hash와 대조한 복사본을 사용한다.

### 테스트

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

테스트 범위와 검증 결과는 [tests/README.md](tests/README.md)에 정리했다.

### 관련 안내

| 목적 | 문서 |
| --- | --- |
| Hawk Slurm 평가 실행 | [Hawk 실험](docs/hawk.md) |
| H200 단일 GPU 실행 | [H200 실행](docs/h200.md) |
| AGA01 실행 설정 | [AGA01 Replanning 실험](docs/replanning.md) |
| Task별 학습과 checkpoint 전달 | [학습 안내](docs/multitask_training.md) |
| 데이터 확인과 단일 rollout | [평가 CLI](docs/implementation.md#jyheo-실행-순서) |
| 환경과 dependency | [Setup](docs/setup.md) |

### 협업

공통 코드는 `main`에서 받고, 실행에 사용한 commit과 결과 폴더의 절대 경로를 기록한다. dvkim은 결과 폴더에 jyheo의 읽기 권한을 설정하고 경로를 공유한다. 계획과 결과는 [공용 Notion](https://app.notion.com/p/3fdd0a6df1db8079afe4d8b8b2fdf2d7)에 정리한다.

### 참고

- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- [When One Step Is Enough](https://arxiv.org/abs/2610.30735)
- [Coupling Execution Horizon and Sampling Depth](https://arxiv.org/abs/2610.32102)

기반 코드의 저작권과 사용 조건은 [robomimic LICENSE](vendor/robomimic/LICENSE)를 따른다.
