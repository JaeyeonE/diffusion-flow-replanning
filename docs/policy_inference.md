# 정책 구현 전달 안내 (dvkim)

dvkim은 아래 파일의 TODO를 채워 모델을 학습하고 행동을 생성한다. jyheo는 adapter로 이 함수를 Can 평가에 연결한다.

### 작업 시작

```bash
git fetch origin
git switch -c policy/dvkim-can origin/policy/model-handoff
```

이 branch에서 모델 구현과 학습 코드를 작성하고 commit hash를 공유한다.

### 역할

| 담당 | 범위 |
| --- | --- |
| dvkim | Diffusion 학습(공식 robomimic), Flow 학습, `load_policy`, `generate_actions`(Diffusion은 DDIM 호출, Flow는 Euler 구현), handoff 파일 |
| jyheo | 평가 adapter(H개 선택·normalization 해제·NFE·시간 측정), DDIM scheduler 격자, simulator rollout, 지표 |

### 채울 파일

| 파일 | 할 일 |
| --- | --- |
| `policy_models/diffusion.py` | `load_policy`, `generate_actions` (sampler `ddim`) |
| `policy_models/flow.py` | `load_policy`, `generate_actions` (sampler `euler`), 필요하면 `compute_loss` |
| `policy_models/flow_algo.py` | Flow 학습용 robomimic 알고리즘 `flow_policy` 등록 (추가) |
| `templates/handoff/*.json` | 전달 디렉터리에 복사해 실제 값으로 채운다. [템플릿 설명](../templates/handoff/README.md) |

`scripts/example_generate.py`로 입출력을 확인한다. 함수 규격 변경은 jyheo와 함께 맞춘다.

### 함수 규격

```python
load_policy(checkpoint, device) -> torch.nn.Module
generate_actions(policy, observations, *, initial_noise, steps, sampler) -> torch.Tensor
```

- `load_policy`: **EMA 가중치**를 `device`에 올린다. `ckpt["model"]["ema"]`가 없으면 오류를 낸다.
- `observations`: 원래 state 관측. 아래 순서의 dict이며 값은 torch float32 `(B, 2, D)`다.

  | key | D |
  | --- | --- |
  | `object` | 14 |
  | `robot0_eef_pos` | 3 |
  | `robot0_eef_quat` | 4 |
  | `robot0_gripper_qpos` | 2 |

- `initial_noise`: torch float32 `(B, 16, 7)`. 시작 noise로 사용한다. 같은 입력과 noise에서 같은 출력을 생성한다.
- `steps`: K. 실제 network 호출 수와 같아야 한다.
- 반환: normalization 공간의 torch float32 `(B, 16, 7)`, `[-1, 1]`로 clip. index 0은 이전 제어 시점이다.
- jyheo의 adapter: index 1부터 H개 선택, normalization 역변환, simulator 실행.

**Diffusion:** 공식 robomimic `diffusion_policy`로 학습한다. 생성은 `DiffusionPolicyUNet._get_action_trajectory`와 같은 순서이되 `torch.randn` 대신 `initial_noise`를 쓴다. DDIM은 학습 schedule을 `policy_study.adapters.eval_config_dict`와 같은 규칙으로 복사해 만든다. jyheo가 구현할 DDIM scheduler는 모든 K에서 timestep 99로 시작한다. `edges = np.rint(np.linspace(100, 0, K + 1)).astype(np.int64) - 1`의 인접한 두 값을 각 update의 `(t, prev_t)`로 사용하고, 마지막에는 −1로 이동한다. `eta=0`, 최종 누적 alpha=1이다. [sampling 설정](https://app.notion.com/p/409d0a6df1db816a859fc957a95e3863)을 따른다. 현재 평가 코드의 기본 scheduler를 이 규칙으로 연결하는 작업은 jyheo가 맡는다.

**Flow:** Diffusion과 같은 `ConditionalUnet1D`와 관측 encoder를 쓴다.

- 학습: `x_u = (1 - u) z + u a`, target `a - z`. `u ~ U[0, 1]`, `z`는 표준 정규분포.
- 시간 입력: `99 * u`를 float Tensor `(B,)`로 전달한다. Python scalar는 정수로 바뀌는 경로가 있다.
- Euler: `u_i = i / K`, `x ← x + v(x, 99 u_i) / K`를 K번 반복한다. NFE는 K다.

### checkpoint.pth 요구사항

robomimic `TrainUtils.save_model` 형식을 두 방법 모두 따른다. 공통 평가기가 같은 필드를 읽는다.

| key | 내용 |
| --- | --- |
| `algo_name` | Diffusion은 `diffusion_policy`. Flow는 실제 등록 이름 |
| `config` | 학습 config JSON 문자열. 전달하는 `config.json`과 같은 내용 |
| `model` | `nets`, `ema`. `ema`는 `None`이 아니어야 한다 |
| `shape_metadata` | `ac_dim=7`, `all_shapes`에 위 관측 4개 |
| `env_metadata` | Can 데이터에서 읽은 값 그대로 |
| `action_normalization_stats` | `actions`의 `scale`·`offset`. `normalization.json`과 같은 값 |

관측은 `hdf5_normalize_obs=false`로 원래 state 값을 사용한다. 행동은 `train.action_config.actions.normalization="min_max"`로 train 180개 demo의 차원별 최소·최대를 `[-0.999999, 0.999999]`에 맞춘다.

### 전달 디렉터리

GitHub에는 모델·학습 코드와 실행 안내를 PR로 올린다. 산출물은 git이 무시하는 `checkpoints/` 아래에 두고 서버 경로를 PR에 적는다.

```text
checkpoints/can/{method}_seed0/     # method: diffusion | flow
├── checkpoint.pth
├── config.json
├── normalization.json
├── metadata.json
├── example_input.npz
└── example_output.npz
```

seed 0의 짧은 학습 결과를 먼저 전달한다. 연결 확인 후 seed 0·1·2를 각각 200,000 update까지 학습하고 최종 EMA를 같은 구조로 `checkpoints/can/full_train/{method}_seed{N}/`에 전달한다. 짧은 학습 결과는 덮어쓰지 않는다. 본평가 설정의 checkpoint 경로는 jyheo가 이 위치에 맞춘다.

### 학습과 전달 파일 생성

update 수는 `--num-epochs × --epoch-every-n-steps`다. 짧은 학습은 20 × 100 = 2,000 update, 최종 학습은 200 × 1,000 = 200,000 update다. robomimic이 epoch마다 1GB `last.pth`를 저장하므로 최종 학습은 epoch을 크게 잡는다. cosine LR schedule 길이는 총 update 수로 같다. Flow는 `policy_models/flow_algo.py`가 robomimic에 `flow_policy`로 등록한다.

```bash
python scripts/train_policy.py --method flow --dataset data/v1.5/can/ph/low_dim_v15.hdf5 \
  --seed 0 --num-epochs 20 --epoch-every-n-steps 100 --output-dir runs/train
python scripts/export_handoff.py --method flow --checkpoint runs/train/flow_seed0/<time>/last.pth \
  --dataset data/v1.5/can/ph/low_dim_v15.hdf5 --out-dir "$OUT" --selected-by "last epoch"
```

`export_handoff.py`는 `checkpoint.pth`, `config.json`, `normalization.json`, `metadata.json`을 만든다. `policy_models/`와 `scripts/`가 commit된 상태에서만 실행되며 그 commit을 `code_commit`에 기록한다.

### 실행 순서

저장소 root에서 실행한다. 예시는 Flow이며 Diffusion은 `flow`를 `diffusion`으로 바꾼다.

**1. 실제 관측과 고정 noise로 입력 만들기.** validation demo에서 연속 두 시점을 뽑는다.

```bash
OUT=checkpoints/can/flow_seed0
mkdir -p "$OUT" runs
python - <<'EOF'
import h5py, numpy as np
KEYS = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
with h5py.File("data/v1.5/can/ph/low_dim_v15.hdf5", "r") as f:
    demos = [d.decode() for d in f["mask/valid"][:1]]
    obs = {k: np.stack([f[f"data/{d}/obs/{k}"][10:12] for d in demos]).astype(np.float32) for k in KEYS}
noise = np.random.default_rng(0).standard_normal((len(demos), 16, 7)).astype(np.float32)
np.savez("checkpoints/can/flow_seed0/example_input.npz", **obs, initial_noise=noise)
EOF
```

**2. 실제 checkpoint로 K=4 출력 만들기.**

```bash
python scripts/example_generate.py --method flow --checkpoint "$OUT/checkpoint.pth" \
  --input "$OUT/example_input.npz" --output "$OUT/example_output.npz" --steps 4 --device cuda:0
```

**3. 재현 확인.** 같은 입력으로 다시 생성해 저장된 출력과 비교한다. 같은 device에서 rtol·atol 1e-4 이내인지 확인한다. jyheo도 같은 명령으로 확인한다.

```bash
python scripts/example_generate.py --method flow --checkpoint "$OUT/checkpoint.pth" \
  --input "$OUT/example_input.npz" --output runs/flow_seed0_replay.npz --steps 4 --device cuda:0 \
  --reference "$OUT/example_output.npz"
```

스크립트가 입력·출력 shape, FP32, 유한값, 출력의 `[-1, 1]` 범위를 검사한다. 미구현 함수는 파일명과 함수명을 오류 메시지로 알려 준다.

### 전달 전 확인

- [x] `checkpoint.pth`의 `ema`가 있고 `config`가 `config.json`과 같다.
- [x] `config.json`이 `templates/handoff/config.json`의 `fixed` 값과 맞는다. seed 0 짧은 학습은 `gradient_updates`만 2,000으로 다르다.
- [x] `normalization.json`과 `metadata.json`의 `null`을 실제 값으로 채웠다.
- [x] `normalization.json`의 `scale`·`offset`이 train 180개 demo에서 직접 계산한 min_max 값과 같다.
- [x] 2단계와 3단계를 실제 checkpoint로 실행했고 3단계가 통과했다.
