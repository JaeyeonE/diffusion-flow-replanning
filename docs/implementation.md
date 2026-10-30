# Can 평가 실행 안내

jyheo는 dvkim의 checkpoint를 같은 초기 장면에서 실행하고 성공률·행동 생성 시간·모델 호출 수·영상을 비교한다.

### 검증 상태

| 항목 | 상태 |
| --- | --- |
| 평가 로직·실험 설정 | 초기 평가 도구는 Mac과 서버에서 44개 테스트 통과 |
| 공통 handoff adapter | aga01에서 전체 66개 테스트 통과. 실제 seed 0 checkpoint의 K별 NFE·reset 재현 확인 |
| 전달 예시 재현 | Diffusion·Flow의 K=4 출력 모두 최대 오차 0 |
| 서버 환경 | Python 3.11.15, torch 2.7.1+cu128, MuJoCo 3.2.7, robosuite 1.5.1, robomimic 0.5.0 |
| Can 데이터 | 200 demos, 23,207 transitions, train 180 / valid 20, 분할 겹침 0 |
| 시연 재생 | 118 step 전체를 두 번 재생. 두 실행 모두 task success, 실행 사이 state·관측 최대 오차 0 |
| 초기 장면 | validation 50개·test 50개, 각 bank 내 중복과 bank 사이 겹침 0 |
| Diffusion 연결 | 임의 가중치로 checkpoint 저장·복원, EMA, 공식 loader 출력 일치, 실제 NFE, 짧은 rollout 확인 |

검증 명령: `python -m unittest discover -s tests -v`. 서버 프로젝트는 `/home/jyheo/policy-sampling-study`다. 검증 JSON은 `runs/server-verification`, 영상은 `videos/can_demo_replay.mp4`에 있다. 학습된 정책의 성공률은 dvkim의 checkpoint로 평가한다.

### 시연 재생과 원본 데이터의 차이

| 비교 | 확인한 값 |
| --- | --- |
| 현재 환경에서 두 번 재생 | 전체 state·관측 오차 0, 모두 task success |
| 원본 대비 전체 state 최대 차이 | 28.4214. 작업공간 밖 Milk 객체의 각속도 성분 |
| 원본 대비 Can 위치 차이 | 최대 5.21cm, 마지막 저장 시점 1.03cm |
| 원본 대비 로봇 끝단 위치 차이 | 최대 1.02mm |

초기 state와 simulation time은 원본과 같다. 이후 궤적 차이의 원인은 추가 확인 대상이다. 본평가에서는 이번에 검증한 설치 버전과 동일한 초기 장면 bank를 두 정책에 함께 사용한다. 자세한 값은 `replay_diagnostic.json`에 기록했다.

### dvkim이 전달할 것

| 산출물 | 필요한 내용 |
| --- | --- |
| 데이터 정보 | dataset SHA-256, train/valid demo 목록 또는 HDF5 mask |
| Diffusion checkpoint | 공식 robomimic checkpoint, 학습 config, training seed, `shape_metadata`, `env_metadata`, 관측·행동 normalization 통계 |
| Flow checkpoint와 생성 함수 | 모델 가중치, 같은 metadata, `policy_models/flow.py`의 `load_policy`·`generate_actions`(Euler) |
| 공통 설정 | 관측 2, 예측 16, `frame_stack=2`, `seq_length=16`, 동일 행동 표현과 normalization |

**전달 순서:** dvkim이 작은 checkpoint와 config, K=4 예시 입력·출력을 먼저 전달한다. jyheo가 입력·출력과 짧은 rollout을 확인한다. 이어 최종 checkpoint를 받아 같은 장면에서 K와 H를 바꿔 평가한다. 파일 목록과 함수 규격은 [정책 구현 전달 안내](policy_inference.md)에 있다.

### Flow adapter 규격

`policy_study.handoff:flow_factory`가 `policy_models.flow`의 함수를 공통 평가기에 연결한다.

```python
factory(checkpoint, device, sampler, steps, action_horizon) -> adapter
adapter.reset(seed)
adapter.predict(history) -> policy_study.contracts.Prediction
```

- `history`: 관측 key별 `(2, D)` NumPy 배열. 첫 시점에는 첫 관측을 반복한다.
- `Prediction.actions`: 환경 명령으로 변환한 `(H, action_dim)` 배열. 예측 16개 중 **index 1부터 H개**를 반환한다. normalization 해제와 rotation 변환까지 adapter가 처리한다.
- `Prediction.nfe`: 실제 velocity network 호출 수. Euler는 보통 K, RK4는 보통 4K다.
- `Prediction.latency_s`: device 동기화 후 측정한 전체 생성 시간. 관측 처리·sampling·행동 변환을 포함한다.
- adapter 필드: `obs_keys`, `action_dim`, `obs_horizon=2`, `prediction_horizon=16`, `action_horizon=H`, `metadata`.
- metadata 필수 항목: `train_seed`, `env_metadata`. sampler grid, dtype, normalization 방식도 함께 기록한다.
- 같은 `reset(seed)`와 입력은 같은 출력을 만들어야 한다. Flow의 시간 입력은 float Tensor다.

### 공통 handoff adapter

`policy_study/handoff.py`가 위 규격을 구현한다. `--plugin policy_study.handoff:diffusion_factory`(sampler `ddim`) 또는 `policy_study.handoff:flow_factory`(sampler `euler`)로 쓴다. 두 factory 모두 dvkim의 `load_policy`·`generate_actions`를 수정 없이 호출한다.

- 입력: raw 관측 `(2, D)`를 float32 `(1, 2, D)`로 바꾼다. `initial_noise` `(1, 16, 7)`은 `reset(seed)`로 seed를 정한 adapter 전용 `torch.Generator(device)`에서 뽑는다. 같은 seed는 같은 호출 순서의 출력을 재현한다.
- 출력: normalized `(1, 16, 7)`의 shape·dtype·유한값·`[-1, 1]`을 검사한다. index 1부터 H개를 checkpoint의 `action_normalization_stats["actions"]`로 `raw = normalized * scale + offset` 변환한다.
- EMA: `load_policy` 결과가 `ckpt["model"]["ema"]`와 같은지 확인하고 eval mode와 `inference_mode`로 실행한다.
- NFE: 실제 `noise_pred_net` forward hook으로 센다. 호출 수가 K와 다르거나 network 시간 입력이 기록한 grid와 다르면 오류를 낸다.
- latency: device 동기화 후 관측 변환·noise·생성·행동 변환을 포함해 잰다.
- metadata: checkpoint SHA-256, `env_metadata`, `train_seed`, method, sampler, K, H, EMA, device, dtype, normalization 값. Diffusion은 `diffusion.ddim_edges`의 `sampler_grid`·`start_timestep`(99)·`timestep_edges`, Flow는 u grid·`time_scale`(99)·`time_inputs`를 저장한다.
- 지원 범위: Can(`PickPlaceCan`) low_dim raw 관측, 단일 `actions` key의 7차원 axis-angle 행동, action normalization `null`(identity stats) 또는 `min_max`. To=2, Tp=16, H=1~15. Diffusion은 epsilon prediction, T=100, K=1~100을 사용한다.

seed 0의 2,000 update checkpoint는 action normalization이 `null`이며 scale=1, offset=0이다. 연결 검증은 이 설정을 따른다. 본학습은 공통 설정의 `min_max`를 적용한 뒤 시작한다.

### 기존 DiffusionAdapter

공식 `RolloutPolicy`가 관측 normalization와 행동 역변환을 처리한다. 내부 queue에서 H개를 꺼내 공통 평가기에 넘긴다. 첫 호출에서만 모델을 실행하며, 실제 사용한 EMA network의 forward hook으로 NFE를 센다.

DDIM은 학습 때의 noise schedule을 복사해 만든다. K와 H는 checkpoint의 사본에 적용한다. 평가 결과에는 **실제 timestep 배열과 첫 timestep**을 저장한다.

**K=1 해석:** diffusers 0.11.1의 기본 spacing과 `steps_offset=0`에서는 timestep이 `[0]`이다. 본평가는 모든 K에서 timestep 99로 시작하도록 정했다. 공통 handoff adapter는 `policy_models.diffusion.ddim_edges`의 실제 다음 timestep을 참조한다. [sampling 설정](https://app.notion.com/p/409d0a6df1db816a859fc957a95e3863) [공식 scheduler 코드](https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/schedulers/scheduling_ddim.py)

### 서버 설치

GPU 0에서 실행한다. 설치 스크립트는 별도 venv를 만들고 CUDA 계산, 라이브러리 import, 설치 버전 기록을 수행한다. 기반 Python은 3.11을 권장한다.

```bash
cd ~/policy-sampling-study
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
TORCH_SPEC='torch==2.7.1 torchvision==0.22.1' \
DOWNLOAD_DATASET=1 bash scripts/setup_env.sh
source .venv/bin/activate
mkdir -p runs videos
```

위 wheel 조합은 [PyTorch 공식 설치 목록](https://pytorch.org/get-started/previous-versions/#v271)과 [Blackwell 지원 안내](https://pytorch.org/blog/pytorch-2-7/)를 따르며, 서버 GPU 0에서 CUDA 계산을 통과했다. Python 3.11이 없다면 먼저 별도 Conda 환경에 설치하고 활성화한다. 설치 결과는 `logs/setup_*.log`, `logs/freeze_*.txt`에 남는다.

데이터 경로는 공식 vendor registry를 따른다. 기존 `amandlek/robomimic` 주소는 현재 [robomimic/robomimic_datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets/tree/main/v1.5/can/ph)로 연결된다. 다운로드한 파일의 SHA-256으로 두 사람의 데이터를 맞춘다.

공식 robomimic의 첫 import는 CLIP 캐시도 내려받는다. 이번 서버에서는 최초 실행에 수 분이 걸렸다.

### jyheo 실행 순서

```bash
DATA=data/v1.5/can/ph/low_dim_v15.hdf5
python -m policy_study.cli inspect --dataset "$DATA" --out runs/dataset.json
python -m policy_study.cli smoke --dataset "$DATA" --video videos/demo.mp4 --out runs/smoke.json
python -m policy_study.cli make-bank --dataset "$DATA" --count 50 --seed 1001 --split validation --out runs/validation.json
python -m policy_study.cli make-bank --dataset "$DATA" --count 50 --seed 2001 --split test --exclude-bank runs/validation.json --out runs/test.json
python -m policy_study.cli evaluate --plugin policy_study.handoff:diffusion_factory --method diffusion --checkpoint checkpoints/can/diffusion_seed0/checkpoint.pth --bank runs/test.json --sampler ddim --steps 4 --action-horizon 8 --out runs/dp_s0_k4_h8.jsonl
python -m policy_study.cli evaluate --plugin policy_study.handoff:flow_factory --method flow --checkpoint checkpoints/can/flow_seed0/checkpoint.pth --bank runs/test.json --sampler euler --steps 4 --action-horizon 8 --out runs/flow_s0_k4_h8.jsonl
python -m policy_study.cli summarize runs/dp_s0_k4_h8.jsonl runs/flow_s0_k4_h8.jsonl
python -m policy_study.cli compare --a runs/dp_s0_k4_h8.jsonl --b runs/flow_s0_k4_h8.jsonl
```

plugin 없는 `evaluate`는 기존 `DiffusionAdapter`(공식 `RolloutPolicy`, diffusers scheduler grid)다. `policy_study.handoff` plugin은 `ddim_edges` grid로 Flow와 같은 경로를 쓴다. validation 장면으로 연결을 점검하고 최종 200,000 update의 EMA checkpoint를 test 장면에서 평가한다.

### checkpoint 연결 점검

```bash
python scripts/smoke_checkpoint.py --dataset "$DATA" --out-dir runs/checkpoint_smoke
```

공식 U-Net의 임의 가중치로 저장·복원과 추론 연결을 확인하는 명령이다. 이번 검증에서 파라미터는 65,878,279개였고, K=4의 실제 NFE는 4, K=1은 1이었다. 반환 행동은 `(8, 7)`이며 같은 seed의 반복 출력과 공식 loader 출력이 정확히 일치했다. 결과 JSON은 `kind=random_initialization_smoke`로 구분한다.

### 결과 읽기

- **smoke:** 같은 demo를 fresh environment 두 개에서 재생한다. state·관측 오차, 공식 task 성공 판정, 두 카메라 영상을 기록한다.
- **episode JSONL:** 초기 상태 ID, 학습·추론 seed, 성공 여부, `control_steps`(환경 실행 횟수), `steps`(sampler K), NFE, 생성 시간, 종료 사유를 저장한다.
- **`.meta.json`:** checkpoint·bank checksum, 설정, sampler grid, 패키지 버전과 코드 상태를 저장한다.
- **영상:** `--video-dir`로 agentview와 robot0_eye_in_hand를 같은 physics step에서 촬영한다. 시간 비교는 영상 없이 warmup 후 실행한 기록을 쓴다.
- **성공률:** 정상 실행한 episode가 분모다. 실행 오류나 저장 오류가 있으면 조건을 `incomplete`로 표시한다. 원인을 고친 뒤 새 파일로 다시 수집한다.
- **비교:** 학습 seed별 결과를 먼저 확인한다. `compare`의 구간은 한 학습 seed에서 장면에 따른 불확실성을 나타낸다. 같은 결과만 나온 작은 표본으로 성능 동등성을 확정할 수는 없다.
- **실패 분석:** 영상과 `--artifact-dir`의 행동·state 기록을 함께 보고 집기·운반·배치·시간 초과를 분류한다.
