# Sampling step과 replanning 간격 비교

현재 실행 계획은 [H200 안내](h200.md)를 따른다. 이 문서는 AGA01 두 GPU에 나누어 실행할 때의 설정을 설명한다.

기존 H=8 평가에 H=2를 추가해, action 생성에 쓰는 계산과 최신 관측으로 action을 수정하는 빈도의 관계를 비교한다. 기존 checkpoint를 그대로 사용한다.

### 비교 조건

| 항목 | 설정 |
| --- | --- |
| Task | Can, Square, Lift, ToolHang, Transport |
| Policy | Diffusion+DDIM, Flow+Euler |
| Train seed | 0, 1, 2 |
| Sampling step K | 1, 4, 16 |
| 실행 action 수 H | 2, 8 |
| Test scene | task마다 기존 공통 50개 |
| 신규 H=2 | 90 conditions, 4,500 episodes |
| 재사용 H=8 | K=1·4·16의 4,500 episodes |

같은 K에서 H=2와 H=8의 성공률을 비교한다. K=4,H=2와 K=16,H=8은 계산량의 기준인 K/H가 2로 같다. 실제 비용은 network 호출 횟수인 NFE와 생성 시간으로 확인한다.

### GPU 분담과 예상 시간

| 담당 | Worker | 작업 | 예상 시간 |
| --- | --- | --- | --- |
| dvkim, GPU 0 | `gpu0_transport` | Transport H=2 900 episodes와 H=8 시간 재측정 900 episodes | 약 13시간 |
| jyheo, GPU 1 | `gpu1_other` | Can·Square·Lift·ToolHang H=2 3,600 episodes | 약 9시간 |

기존 episode 길이와 처리 속도를 기준으로 추정했다. 모든 episode가 최대 길이까지 진행하는 시나리오는 각각 약 17시간과 19시간이다. 설치, CPU 경합, 재시도 시간은 별도다. 36시간씩 예약하고 완료하면 자원을 반납한다.

Transport의 새 H=8 결과는 GPU 0에서의 시간 비교에 사용한다. 본 성공률 비교는 기존 H=8 결과를 기준으로 한다.

### 실행 순서

| 단계 | dvkim, GPU 0 | jyheo, GPU 1 |
| --- | --- | --- |
| Prepare | checkpoint·scene·source 확인 | checkpoint·scene·source 확인 |
| Validation | Transport H=2, 18 episodes | 나머지 4 task H=2, 72 episodes |
| 시간 측정 확인 | Transport H=8 replay, 900 episodes | Can H=8 calibration, 18 episodes |
| Main | Transport H=2, 900 episodes | 나머지 4 task H=2, 3,600 episodes |

Validation은 seed 0과 task별 validation scene 3개를 사용한다. Calibration은 Can의 기존 첫 test scene 3개를 두 method, K=1·4·16에서 실행한다. 두 worker의 main 조건은 겹치지 않는다.

### AGA01 실행 명령

최신 `main`을 받은 뒤 repository root에서 실행한다. 기존 평가 코드와 Python 환경을 사용한다.

```bash
git switch main
git pull --ff-only origin main
```

**dvkim 설정**

```bash
WORKER=gpu0_transport
CPU_CORES=0-3
CHECK_STAGE=timing_replay
export CUDA_VISIBLE_DEVICES=GPU-bad6ad7d-070f-3415-b752-9d0096a7b44a
```

**jyheo 설정**

```bash
WORKER=gpu1_other
CPU_CORES=4-7
CHECK_STAGE=calibration
export CUDA_VISIBLE_DEVICES=GPU-843cb0e9-e1e7-8643-d206-4f38033577d3
```

**공통 입력 확인과 계획 생성**

```bash
EVAL_PY=/home/jyheo/policy-sampling-study/.venv/bin/python
BASE_RUN=/home/jyheo/research/1102_sampling-budget-multitask
NEW_RUN="$HOME/research/1105_replanning-budget"

"$EVAL_PY" scripts/prepare_replanning.py \
  --worker "$WORKER" \
  --baseline-dir "$BASE_RUN/results" \
  --checkpoint-inventory "$BASE_RUN/checkpoint_inventory.json" \
  --source-manifest "$BASE_RUN/source_manifest.json" \
  --validation-bank-dir "$BASE_RUN/banks" \
  --source-root "$BASE_RUN/source" \
  --baseline-host aga01 \
  --baseline-gpu-name 'NVIDIA RTX PRO 6000 Blackwell Server Edition' \
  --write-plan "$NEW_RUN"

"$EVAL_PY" scripts/run_replanning.py \
  --plan "$NEW_RUN/plan.json" --stage validation --python "$EVAL_PY"
```

각 계정의 별도 출력 디렉터리에 계획을 만든다. `--write-plan`을 빼면 입력 확인과 계획 출력만 수행한다. 기본 runner 호출도 dry run이며, 실제 실행에는 `--execute`가 필요하다.

`$NEW_RUN/allocation.json`에 예약 정보를 기록한다. `confirmed_by`는 본인 이름, `gpu_uuid`는 위 UUID를 입력한다. `expires_at`은 실제 예약 종료 시각을 `YYYY-MM-DDTHH:MM:SSZ` 형식의 UTC로 적는다. 한국·일본 시각에서 9시간을 빼면 UTC다.

```json
{
  "experiment_id": "1105_replanning-budget",
  "exclusive": true,
  "confirmed_by": "실제 할당 확인자",
  "gpu_uuid": "본인의 CUDA_VISIBLE_DEVICES 값",
  "host": "aga01",
  "expires_at": "확정된 예약 종료 시각"
}
```

**실행**

SSH로 AGA01에 접속한 뒤 tmux session을 연다.

```bash
tmux new -s replanning
```

Tmux 안에서 repository로 이동하고 위 변수를 설정한다. 아래 명령은 validation부터 main까지 순서대로 실행한다. 오류가 발생하면 해당 로그를 확인한다. 재개할 때는 계획 생성 단계 대신 아래 실행 명령부터 사용한다.

```bash
for STAGE in validation "$CHECK_STAGE" main; do
  taskset -c "$CPU_CORES" "$EVAL_PY" scripts/run_replanning.py \
    --plan "$NEW_RUN/plan.json" --stage "$STAGE" --python "$EVAL_PY" \
    --execute --gpu-allocation "$NEW_RUN/allocation.json" || break
  if [ "$STAGE" != main ] && [ ! -f "$NEW_RUN/${STAGE}_receipt.json" ]; then
    "$EVAL_PY" scripts/run_replanning.py \
      --plan "$NEW_RUN/plan.json" --stage "$STAGE" --write-receipt || break
  fi
done
```

완료된 조건은 검증 후 건너뛴다. 단계별 검증 기록인 receipt는 실제 출력과 대조한다. 할당 시간이 끝나면 다음 조건을 시작하기 전에 멈춘다.

```text
1105_replanning-budget/
├── plan.json
├── allocation.json
├── validation/       # H=2 확인 결과와 action trace
├── calibration/      # GPU 1의 Can 시간 점검
├── timing_replay/    # GPU 0의 Transport H=8 재측정
├── main/outputs/     # 담당 task의 H=2 JSONL과 metadata
├── main/logs/        # 조건별 실행 로그와 exit code
└── *_receipt.json   # 완료한 사전 단계의 검증 결과
```

### 결과 분석

두 worker의 결과 경로를 함께 지정한다. 아래 명령의 성공률 기준은 기존 H=8 결과다. 결과를 모은 뒤 한 계정에서 실행한다.

```bash
"$EVAL_PY" scripts/analyze_replanning.py \
  --new-results /home/dvkim/research/1105_replanning-budget \
  --new-results /home/jyheo/research/1105_replanning-budget \
  --baseline-results "$BASE_RUN/results" \
  --output-dir "$NEW_RUN/analysis"
```

시간 비교는 GPU별로 나눠 분석한다. Transport는 `--tasks transport --analysis-purpose timing`과 GPU 0의 `timing_replay` 경로를 사용한다. 나머지 task는 `--tasks can square lift tool_hang --analysis-purpose timing`과 기존 H=8 결과를 사용한다. 각각의 GPU·runtime·실행 근거는 `--timing-evidence PATH`로 연결한다.

`summary.json`은 검증 상태를 담고, CSV는 seed별 결과·3-seed 집계·H별 차이를 담는다. 누락이나 오류가 있으면 exit code 2와 미완성 상태를 반환한다. 출력 디렉터리는 새 경로여야 한다.

### 시간 비교

두 worker는 AGA01 RTX PRO 6000 Blackwell을 사용한다. GPU별 단독 사용, CPU threads 4, OpenBLAS 1, warmup 10 calls, video off, 기존 precision을 맞춘다. 각 worker는 겹치지 않는 physical CPU cores에 고정한다. 다른 사용자의 CPU 부하는 별도로 확인한다.

Calibration은 같은 scene의 생성 1회 median 시간을 비교한다. 10% 차이는 실행 환경을 점검하는 운영 기준이다. 성공률의 동등성을 판단하는 기준과 구분한다. Can의 짧은 점검만으로 다른 task와 장시간 실행의 부하까지 확인할 수는 없다.

시간 비교에는 GPU UUID, runtime, dtype, CPU threads, 예약 정보와 calibration 또는 replay 결과를 연결한다.

### 결과 읽기

- 성공률은 train seed별 50 episodes에서 구한 뒤 3개 seed의 mean과 sample SD를 보고한다.
- H=2−H=8 차이는 같은 train seed·scene을 짝지어 비교한다. Scene bootstrap은 각 checkpoint에서 초기 scene이 달라질 때의 변동을 추정한다.
- 생성 1회 mean·median·p95, episode당 호출 수·NFE·생성 시간 합계, control step당 비용을 함께 본다.
- 빠르게 성공하면 episode 자체가 짧아진다. 성공 episode의 완료 step과 전체 episode 비용을 구분한다.
- H를 바꿔도 observation history는 매 control step 갱신된다. 바뀌는 것은 policy 호출 시점이다.
- H=2에서는 생성 호출이 늘어나므로 같은 episode seed라도 각 control step에서 사용하는 noise가 달라질 수 있다.
- Simulator 시간과 inference latency를 구분한다. 현재 평가는 inference 중 simulator가 기다리는 방식이다.

### 완료 후 공유

- 사용한 commit과 결과 폴더의 절대 경로를 공유한다.
- `main/outputs/`의 조건별 `.meta.json`에서 완료 상태를 확인한다.
- 오류가 있으면 해당 `main/logs/` 파일을 함께 알려준다.
- 결과 폴더에 서로 읽기 권한을 설정한다.

### 기존 결과

- Run ID: `1102_sampling-budget-multitask`
- 서버 경로: `/home/jyheo/research/1102_sampling-budget-multitask`
- [최종 보고서](https://app.notion.com/p/409d0a6df1db81a3b39aff4558c73baa)
- [Replanning 실험 페이지](https://app.notion.com/p/408d0a6df1db81ff9c98c20d9908a6f6)
