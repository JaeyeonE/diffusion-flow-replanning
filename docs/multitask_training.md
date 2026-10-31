# 추가 task 학습과 checkpoint 전달

기존 Can의 Diffusion·Flow 구현을 Square, Lift, ToolHang, Transport에 적용한다. 모델 구현은 dvkim이 작성한 `policy_models/`를 공통으로 사용하고, task별 observation과 action 차원은 `policy_study/tasks.py`에서 관리한다. dvkim은 학습과 checkpoint 전달을, jyheo는 공통 초기 장면 bank 생성과 평가를 맡는다.

| 순서 | `--task` | 환경 | Obs dim | Action dim | 평가 horizon |
| --- | --- | --- | --- | --- | --- |
| 1 | `square` | NutAssemblySquare | 23 | 7 | 400 |
| 2 | `lift` | Lift | 19 | 7 | 400 |
| 3 | `tool_hang` | ToolHang | 53 | 7 | 700 |
| 4 | `transport` | TwoArmTransport | 59 | 14 | 700 |

모두 robomimic PH low_dim v1.5의 train 180개, valid 20개 demo를 사용한다. 입력은 `object`, 각 robot의 `eef_pos`, `eef_quat`, `gripper_qpos`다. Transport는 robot0와 robot1을 함께 사용한다. 각 task를 따로 학습하며 Can checkpoint나 normalization 값을 복사하지 않는다.

## 데이터와 실행 환경

본인 계정의 저장소에서 아래 명령을 실행한다. 서버 환경 설치는 [설치 안내](implementation.md#서버-설치)를 따른다.

```bash
git fetch origin
git switch main
git pull --ff-only origin main
git submodule update --init --recursive
source .venv/bin/activate
python scripts/prepare_tasks.py --download
```

`prepare_tasks.py`는 pinned robomimic registry에서 4개 파일을 내려받고 모든 demo의 차원, 유한 값, train/valid 분리를 검사한다. 데이터는 `data/v1.5/{task}/ph/low_dim_v15.hdf5`에 저장된다. 총 파일 크기는 약 574 MB다. `checkpoints/{task}/{method}_seed{0,1,2}/`도 준비한다. `--download`를 생략하면 현재 데이터만 검사한다.

## 공통 학습 설정

| 항목 | 값 |
| --- | --- |
| Observation / prediction / action horizon | 2 / 16 / 8 |
| Backbone | ConditionalUnet1D, down dims 256 / 512 / 1024 |
| 학습량 | 각 method·seed당 200,000 updates, 200 epochs × 1,000 steps |
| Seeds | 0, 1, 2 |
| Batch / precision | 100 / float32 |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-6 |
| LR / EMA | cosine, warmup 500 / power 0.75 |
| Observation | raw low_dim |
| Action normalization | 해당 task의 train mask에서 min_max 계산, valid에도 같은 값 적용 |
| Diffusion | epsilon prediction, 100 train timesteps, squaredcos_cap_v2 |
| Flow | linear conditional flow matching, target `a - z`, network time `99 * u` |
| 평가 | Diffusion + DDIM, Flow + Euler, K = 1 / 4 / 8 / 16 / 50 / 100, H = 8 |

`train_policy.py`는 min_max 설정을 명시한다. pinned robomimic이 valid의 통계를 별도로 계산하므로 학습 launcher가 valid에 train 통계를 주입한다. 학습 checkpoint에 저장된 scale과 offset을 export와 평가에서 그대로 사용한다.

## 설정 확인과 짧은 학습

먼저 Square의 설정을 출력한다. `--dry-run`은 dataset 검사와 config 생성까지만 실행한다.

```bash
python scripts/train_policy.py --task square --method diffusion \
  --dataset data/v1.5/square/ph/low_dim_v15.hdf5 --seed 0 \
  --num-epochs 200 --epoch-every-n-steps 1000 --dry-run
```

dvkim은 본학습 전에 두 method를 seed 0으로 짧게 실행해 finite loss와 checkpoint 생성을 확인한다. 아래 명령은 학습을 시작하므로 GPU가 배정된 tmux session에서 실행한다.

```bash
tmux new -s square-smoke
export CUDA_VISIBLE_DEVICES=0
for method in diffusion flow; do
  python scripts/train_policy.py --task square --method "$method" \
    --dataset data/v1.5/square/ph/low_dim_v15.hdf5 --seed 0 \
    --num-epochs 1 --epoch-every-n-steps 10 --output-dir runs/smoke/square || break
done
```

짧은 학습 결과는 기능 확인용이다. 본학습에는 별도 출력 경로를 사용한다. 기존 출력 디렉터리가 있으면 launcher가 중단하므로 재실행 시 새 경로를 지정한다.

## 본학습

Square부터 시작하고, 전달 후 같은 명령의 `TASK`를 `lift`, `tool_hang`, `transport` 순서로 바꾼다. 한 task는 두 method × 세 seed로 checkpoint 6개를 만든다.

```bash
tmux new -s square-train
export CUDA_VISIBLE_DEVICES=0
TASK=square
for method in diffusion flow; do
  for seed in 0 1 2; do
    python scripts/train_policy.py --task "$TASK" --method "$method" \
      --dataset "data/v1.5/$TASK/ph/low_dim_v15.hdf5" --seed "$seed" \
      --num-epochs 200 --epoch-every-n-steps 1000 \
      --output-dir "runs/train/$TASK" || break 2
  done
done
```

각 실행의 resolved config와 log는 robomimic 출력 디렉터리에 저장된다. 체크포인트 선택 기준은 200,000 updates를 마친 `last.pth`로 고정한다. 학습 중 loss가 NaN·Inf가 되거나 실행이 실패하면 해당 로그를 함께 공유한다.

## Checkpoint 전달

각 task·method·seed의 실제 `last.pth` 경로를 `CHECKPOINT`에 지정한다. 아래 예시는 Square Diffusion seed 0이다.

```bash
CHECKPOINT=runs/train/square/diffusion_seed0/실제_timestamp/last.pth
python scripts/export_handoff.py --task square --method diffusion \
  --checkpoint "$CHECKPOINT" --dataset data/v1.5/square/ph/low_dim_v15.hdf5 \
  --out-dir checkpoints/square/diffusion_seed0 \
  --selected-by 'last epoch, 200000 updates' --example-device cuda:0
```

export가 checkpoint, 전체 config, normalization, metadata를 기록한다. Metadata에는 task, seed, updates, dataset/checkpoint SHA-256, code commit이 포함된다. 모든 코드 변경을 commit한 상태에서 export한다. 이미 있는 JSON은 덮어쓰지 않는다.

예시 입력은 task별 실제 observation과 고정 noise로 만든다. 다음 예시에서 `TASK`, `METHOD`, `SEED`만 바꾸면 각 전달 폴더에 적용된다.

```bash
TASK=square METHOD=diffusion SEED=0 python - <<'PY'
import os
from pathlib import Path
import h5py
import numpy as np
from policy_study.tasks import TASKS
name, method, seed = os.environ['TASK'], os.environ['METHOD'], os.environ['SEED']
task = TASKS[name]
with h5py.File(Path('data') / task.dataset_relative_path, 'r') as f:
    demo = f['mask/train'][0].decode()
    arrays = {k: f[f'data/{demo}/obs/{k}'][:2].astype(np.float32)[None] for k in task.obs_dims}
arrays['initial_noise'] = np.random.default_rng(0).standard_normal((1, 16, task.action_dim)).astype(np.float32)
with open(f'checkpoints/{name}/{method}_seed{seed}/example_input.npz', 'xb') as out:
    np.savez(out, **arrays)
PY
python scripts/example_generate.py --task square --method diffusion \
  --checkpoint checkpoints/square/diffusion_seed0/checkpoint.pth \
  --input checkpoints/square/diffusion_seed0/example_input.npz \
  --output checkpoints/square/diffusion_seed0/example_output.npz --device cuda:0 --steps 4
```

| 전달 파일 | 내용 |
| --- | --- |
| `checkpoint.pth` | EMA 포함 학습 checkpoint |
| `config.json` | 실제 학습 설정 |
| `normalization.json` | 해당 task train 통계 |
| `metadata.json` | seed, updates, 파일 hash, code commit |
| `example_input.npz` | observation과 고정 initial noise |
| `example_output.npz` | K=4 normalized action chunk |

task별 6개 폴더와 학습 log를 jyheo에게 전달한다. 대용량 checkpoint와 dataset은 Git에 포함하지 않는다. 저장소에는 준비용 README만 둔다.

## jyheo 평가

각 task의 validation scene 50개와 test scene 50개를 별도 생성한다. test bank 하나를 두 method, 세 training seed, 모든 K가 공유한다. Training valid demo와 simulator validation scene bank는 용도가 다르다.

```bash
TASK=square
mkdir -p "runs/$TASK"
python -m policy_study.cli make-bank --dataset "data/v1.5/$TASK/ph/low_dim_v15.hdf5" \
  --split validation --count 50 --seed 0 --out "runs/$TASK/validation.json"
python -m policy_study.cli make-bank --dataset "data/v1.5/$TASK/ph/low_dim_v15.hdf5" \
  --split test --count 50 --seed 10000 --exclude-bank "runs/$TASK/validation.json" --out "runs/$TASK/test.json"
python scripts/run_experiments.py --config "configs/${TASK}_eval.json"
python scripts/run_experiments.py --config "configs/${TASK}_eval.json" --execute
```

각 task는 36개 조건 × 50개 scene으로 1,800 episodes를 평가한다. `square`와 `lift`의 horizon은 400, `tool_hang`과 `transport`는 700이다. Checkpoint와 bank의 환경 metadata가 다르면 평가가 시작되기 전에 거부한다.

## 준비 범위와 검증

2026-11-01에 aga01의 프로젝트 환경에서 다음 항목을 확인했다.

| 검증 | 결과 |
| --- | --- |
| 4개 공식 HDF5 | 모든 demo의 차원·유한 값·train/valid 분리 검사 통과 |
| 4개 환경 | CPU 생성과 reset 통과 |
| 기존 Can 및 추가 task 단위 테스트 | 72개 통과, skip 0 |
| 실제 Transport Diffusion·Flow | 추가 2개 통과, skip 0 |
| Transport Flow 학습 설정 | dry-run에서 min_max와 robot1 입력 확인 |

Transport 추가 테스트는 실제 ConditionalUnet1D로 118-D condition, 14-D finite loss, EMA checkpoint 저장·로드, H=8 action slice, NFE=1과 역정규화를 확인한다. Random initialization을 사용한 CPU 기능 검증이며 optimizer update는 0회다. 학습과 새 task의 learned-policy rollout은 dvkim의 checkpoint 전달 후 진행한다.
