# 평가 조건 설정

`jyheo-replanning-h200.yaml`은 AIGS에서 H200 한 장을 요청하는 pod manifest다. [H200 실행 안내](../docs/h200.md)에 사용 방법을 정리했다.

`jyheo-replanning-hawk.sbatch`는 Hawk에서 A100 두 장을 job 하나로 요청하는 Slurm batch template이다. Config JSON 경로 하나를 인자로 받는다. [Hawk 실행 안내](../docs/hawk.md)에 사용 방법을 정리했다.

`can_eval.json`은 checkpoint 6개에 K 6개와 H=8을 적용하는 기본 계획이다. 총 36조건이며, test bank가 50개 장면이면 1,800 episode다.

```bash
python scripts/run_experiments.py --config configs/can_eval.json
python scripts/run_experiments.py --config configs/can_eval.json --execute
```

첫 명령은 실행할 명령을 보여준다. `--execute`를 붙이면 모든 입력과 출력 경로를 검사한 뒤 순서대로 실행한다. 한 조건에서 오류가 나면 그 지점에서 멈춘다.

| 항목 | 설정할 내용 |
| --- | --- |
| `root` | JSON 파일 위치에서 본 프로젝트 루트. 기본 `..` |
| `bank` | 모든 조건에서 함께 쓸 초기 장면 JSON |
| `output_dir` | 새 결과 디렉터리 |
| `sampler_steps` | 생성 단계 K. 기본 1·4·8·16·50·100 |
| `action_horizons` | 새 관측 전 실행할 행동 수 H. 기본 8 |
| `models` | 모델 이름, 방법, sampler, 학습 seed, checkpoint, adapter plugin |
| `horizon` | episode의 최대 제어 step 수 |
| `base_seed` | 장면별 생성 noise seed의 시작값 |
| `warmup_calls` | 시간 측정 전 warmup 횟수. 기본 10 |

`bank`, `checkpoint`, `output_dir`는 모두 `root` 기준이다. 설정 파일을 복사해 다른 위치에 두면 `root`도 맞춘다. 결과 파일 이름에는 모델 이름·학습 seed·K·H가 들어간다.

### 실행 준비

- checkpoint 기본 경로는 handoff 구조와 같은 `checkpoints/can/{method}_seed{N}/checkpoint.pth`다. dvkim이 전달한 위치가 다르면 실제 파일에 맞춘다.
- 두 방법 모두 `policy_study.handoff`의 factory로 연결한다. Diffusion은 timestep 99에서 시작하고 Flow는 Euler를 사용한다. [실행 안내](../docs/implementation.md)
- 같은 초기 장면 bank를 두 방법에 적용한다. 기존 결과가 있으면 새 `output_dir`를 지정한다.

### 추가 비교

H 비교는 설정을 복사하고 `sampler_steps`를 `[4, 16]`, `action_horizons`를 `[2]`로 바꾼다. 기본 H=8 결과와 함께 분석한다.

RK4 비교는 Flow adapter에 RK4를 구현한 뒤 진행한다. Flow 모델 3개만 두고 `sampler`를 `rk4`, `sampler_steps`를 `[1, 2, 4]`로 설정한다. 각각 NFE 4·8·16에 해당하므로 Euler의 K 4·8·16과 비교한다. 실제 NFE는 adapter가 센 값을 사용한다. H=8과 평가 bank는 같다.

추가 task는 `square_eval.json`, `lift_eval.json`, `tool_hang_eval.json`, `transport_eval.json`을 사용한다. 각 config는 해당 task의 bank와 checkpoint 6개를 연결하며 36개 조건을 생성한다. 실행은 [추가 task 안내](../docs/multitask_training.md)를 따른다.
