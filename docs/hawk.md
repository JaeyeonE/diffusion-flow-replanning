# Hawk에서 K와 H 비교하기

K=1·4·16, H=2·8을 Hawk의 A100 40GB 두 장에서 비교한다. Slurm job 하나 안에서 worker 두 개가 독립적으로 평가한다. 각 worker는 자기 GPU에서 H=8을 측정하고, 이 값을 H=2의 비교 기준으로 사용한다.

### 실험 구성

| Worker | `SLURM_PROCID` | Task | validation | reference (H=8) | main (H=2) |
| --- | ---: | --- | ---: | ---: | ---: |
| `worker0` | 0 | can, square, lift, tool_hang | 48 / 144 | 72 / 3,600 | 72 / 3,600 |
| `worker1` | 1 | transport | 12 / 36 | 18 / 900 | 18 / 900 |
| 합계 | | 5 tasks | 60 / 180 | 90 / 4,500 | 90 / 4,500 |

표의 값은 조건 수 / episode 수다. 한 task의 method, seed, K와 두 H는 모두 같은 worker에서 실행되므로 같은 GPU UUID와 CPU affinity를 사용한다. Worker 분담은 코드(`experiment_tools/hawk/stages.py`)에 고정되어 있고, 두 worker가 5개 task를 겹침과 누락 없이 나누는지 매번 검사한다.

Task별 episode 길이와 simulation 비용이 달라 task 수만으로 소요 시간을 판단하기 어렵다. Validation과 초기 reference 실측으로 예상 종료 시각을 갱신한다.

### Slurm 요청

| 항목 | 값 |
| --- | --- |
| Job name | `jyheo_dvkim_replanning` |
| Partition / account / QOS | `a100_40g` / `m-gpu` / `m-qos` |
| GPU | 2장 (`--ntasks=2 --gpus-per-task=1`) |
| CPU | worker당 4개, 총 8개 |
| Memory | 64G (node 1개, job 전체) |
| Walltime | 36시간 |
| Requeue | 사용하지 않음 (`--no-requeue`) |

Batch template은 [configs/jyheo-replanning-hawk.sbatch](../configs/jyheo-replanning-hawk.sbatch)다. Node 전체를 독점하지 않고 위 자원만 명시적으로 요청한다. Template은 `srun` 하나로 두 worker를 띄운다.

```bash
srun --ntasks=2 --gpus-per-task=1 --gpu-bind=single:1 --cpus-per-task=4 --cpu-bind=cores \
     --kill-on-bad-exit=1 --label "$PY" -B "$TOOLS/scripts/hawk_replanning.py" worker --config "$CONFIG"
```

QOS 한도는 사용자당 GPU 4장(`MaxTRESPU=gres/gpu=4`)이고 account는 다른 사용자와 공유한다. 같은 account에서 GPU를 이미 쓰고 있으면 이 job은 대기열에서 기다릴 수 있다. 36시간은 예약할 수 있는 최대 시간이며 예상 소요 시간이 아니다.

공유 account이므로 다른 사용자의 job과 전역 환경은 건드리지 않는다. 상태 확인은 `squeue --me`로 하고, 취소가 필요하면 본인 job ID에만 `scancel`을 쓴다.

### 준비할 파일

입력은 [H200 안내](h200.md#준비할-파일)와 같다. AGA에서 옮긴 baseline snapshot은 수정하지 않고, 기록된 원래 경로는 `maps`로 새 위치에 연결한다. 복사본은 SHA-256으로 원본 기록과 대조한다.

| 항목 | 설정 |
| --- | --- |
| Python | 3.10 또는 3.11, worker 실행 중에는 고정 |
| NumPy / robomimic / robosuite | 1.26.4 / 0.5.0 / 1.5.1 |
| MuJoCo / diffusers / h5py | 3.2.7 / 0.11.1 / 3.16.0 |
| PyTorch / CUDA | Hawk driver에 맞는 build, profile에 기록 |
| CPU threads | OMP 4, MKL 4, OpenBLAS 1, TF32 override 0 |

평가 코드는 원본 source snapshot(`source_root`)에서 실행하고, 실행·분석 도구는 별도의 최신 checkout(`orchestration_root`)에서 부른다. 두 폴더는 서로 겹치면 안 된다.

### Config JSON

Batch script는 config JSON 경로 하나만 받는다. 모든 경로는 절대 경로이며 `..`를 쓸 수 없다. 알 수 없는 key가 있으면 거부한다.

| Key | 내용 |
| --- | --- |
| `experiment_id` | `1106_replanning-hawk` |
| `experiment_dir` | campaign root. 폴더 이름은 `1106_replanning-hawk`이고 부모 폴더는 미리 있어야 한다. 입력 폴더, source, checkout, Python 환경과 겹치거나 symlink이면 거부한다 |
| `python` | 프로젝트 전용 Python 실행 파일 |
| `source_root` | 원본 평가 코드 snapshot (`policy_study/`, `policy_models/`). 모든 rollout의 작업 폴더 |
| `orchestration_root` | `scripts/hawk_replanning.py`가 있는 checkout. 실제로 실행되는 코드와 같아야 한다 |
| `baseline_dir` | 옮긴 AGA 결과 폴더 (기존 H=8 metadata) |
| `checkpoint_inventory` | baseline의 `checkpoint_inventory.json` |
| `source_manifest` | baseline의 `source_manifest.json` |
| `validation_bank_dir` | `<task>/validation.json` bank 폴더 |
| `maps` | 기록된 checkpoint·bank 경로를 새 위치로 바꾸는 `"OLD=NEW"` 목록 |

예시의 `<WORK>`는 Hawk의 실제 작업 폴더로 바꾼다.

```json
{
  "experiment_id": "1106_replanning-hawk",
  "experiment_dir": "<WORK>/research/1106_replanning-hawk",
  "python": "<WORK>/diffusion-flow-replanning/.venv/bin/python",
  "source_root": "<WORK>/hawk-inputs/baseline/source",
  "orchestration_root": "<WORK>/diffusion-flow-replanning",
  "baseline_dir": "<WORK>/hawk-inputs/baseline/results",
  "checkpoint_inventory": "<WORK>/hawk-inputs/baseline/checkpoint_inventory.json",
  "source_manifest": "<WORK>/hawk-inputs/baseline/source_manifest.json",
  "validation_bank_dir": "<WORK>/hawk-inputs/baseline/banks",
  "maps": [
    "/home/jyheo/research/1102_sampling-budget-multitask=<WORK>/hawk-inputs/baseline",
    "/home/dvkim/research/diffusion-flow-replanning/checkpoints=<WORK>/hawk-inputs/checkpoints"
  ]
}
```

### 제출 전 점검

Login node에서 config, baseline 90조건, checkpoint·bank·source hash, worker 분담과 package 버전을 확인한다. GPU profile과 할당 기록은 job이 시작된 뒤 생성한다.

```bash
PY=<WORK>/diffusion-flow-replanning/.venv/bin/python
CONFIG=<WORK>/hawk-config.json
cd <WORK>/diffusion-flow-replanning
"$PY" scripts/hawk_replanning.py prepare --config "$CONFIG"
sbatch --test-only configs/jyheo-replanning-hawk.sbatch "$CONFIG"
sbatch configs/jyheo-replanning-hawk.sbatch "$CONFIG"
```

Slurm log는 제출한 폴더의 `jyheo_dvkim_replanning-<JOBID>.out`에 저장된다.

### Worker 동작

각 worker는 할당 안에서 다음 순서로 진행하고, 한 단계라도 실패하면 멈춘다.

1. `SLURM_PROCID`로 worker를 고르고 job·step ID, task 수, CPU 수, job name을 확인한다.
2. `<experiment_dir>/<worker>.lock`을 만든다. 같은 worker가 이미 실행 중이면 여기서 멈춘다.
3. Baseline과 입력 hash를 다시 확인한다.
4. Slurm이 준 `CUDA_VISIBLE_DEVICES`에서 PyTorch device 0의 UUID(`get_device_properties(0).uuid`)를 읽고 `nvidia-smi`로 A100 40GB인지 확인한다. Slurm의 숫자 값으로 물리 GPU 번호를 추정하지 않는다.
5. `CUDA_VISIBLE_DEVICES`를 그 UUID로 고정하고 GPU, driver, Python, package 버전, CPU affinity(4개)를 profile로 기록한다.
6. `scontrol show job`의 `EndTime`(실제 시작 시각 + 시간 제한)을 UTC로 바꿔 만료 시각으로 쓴다. Partition, account, QOS, GPU 수, requeue 여부도 확인하고 원본 출력을 증거로 남긴다.
7. 첫 실행이면 계획(`plan.json`)을 만든다. 계획이 이미 있으면 다시 만든 계획과 같은지 확인하고 덮어쓰지 않는다.
8. `allocations/slurm-<JOB>.<STEP>.json`에 할당 기록을 남기고 validation, reference, main을 순서대로 실행한다. 각 조건 전에 만료 시각, `scontrol` 기록, GPU·runtime·CPU affinity, source hash를 다시 확인한다.

### 진행 확인과 재개

```bash
"$PY" scripts/hawk_replanning.py status --config "$CONFIG"
```

`status`는 완료된 조건을 모두 다시 검증해 단계별 개수를 보여준다. GPU를 쓰지 않고 파일도 쓰지 않는다.

자동 재시도와 requeue는 없다. 한 worker가 실패하면 `--kill-on-bad-exit=1`이 다른 worker도 멈춘다. 중간에 끊긴 조건, 실패한 조건, 남아 있는 lock 파일은 log를 확인한 뒤 사람이 처리한다. 다시 제출하면 검증을 통과한 조건은 건너뛴다. 단, 기존 계획의 profile과 GPU UUID, host, Python, CPU affinity가 모두 같아야 이어서 실행한다. 다르면 worker가 멈춘다.

### 분석

두 worker가 모두 끝나면 login node에서 실행한다. 출력 폴더는 새 폴더여야 한다.

```bash
EXP=<WORK>/research/1106_replanning-hawk
"$PY" scripts/hawk_replanning.py analyze --config "$CONFIG" --out "$EXP/analysis"
```

한 worker만 먼저 보려면 `--worker worker1`을 붙인다. 이때 전체 집계는 만들지 않는다.

| 경로 | 내용 |
| --- | --- |
| `worker0/`, `worker1/` | worker별 계획, 단계 receipt, 결과, log, 할당 기록 |
| `<worker>/reference/main/outputs/` | H=8 결과 |
| `<worker>/main/outputs/` | H=2 결과 |
| `analysis/<worker>/report/` | worker별 H8·H2 성공률과 시간 비교 |
| `analysis/<worker>/timing-evidence.json` | 그 worker의 GPU·runtime·CPU affinity 근거 |
| `analysis/overall/` | 5개 task 성공률 집계 (`summary.json`, CSV) |

시간 비교는 worker별 보고서에서만 공식 결과로 본다. 두 worker는 다른 물리 GPU에서 측정했으므로 전체 집계에서는 시간 차이를 계산하지 않고, 각 행에 worker와 GPU UUID를 표시한다. 전체 집계는 두 worker 계획이 5개 task를 정확히 한 번씩 덮고, 같은 입력을 쓰고, GPU와 CPU를 공유하지 않았는지 확인한 뒤에만 만든다.

Node, CPU memory bandwidth, 파일 시스템은 다른 job과 공유될 수 있으므로 wall-clock 시간에 영향을 줄 수 있다. 이 내용은 worker별 보고서의 limitation에 기록된다.
