# 환경 구성

### 기반 코드

robomimic은 submodule로 연결했다. 데이터 로더, Diffusion Policy, 환경 wrapper, checkpoint 저장을 재사용한다.

- Repository: https://github.com/ARISE-Initiative/robomimic
- Tag: `v0.5.0`
- Commit: `ae5799f0fae05c4559ee1f9645b0f77eb5251929`

공통 평가 코드는 `policy_study`에 두고 Flow는 dvkim의 adapter로 연결한다. [실행 명령과 전달 규격](implementation.md)을 따른다. `vendor/robomimic`의 변경이 필요하면 먼저 patch를 공유하고 적용 방법을 남긴다. 두 사람이 같은 upstream commit을 사용하도록 submodule 버전을 유지한다.

### 라이브러리

| 구성 | 역할 | 기준 |
| --- | --- | --- |
| robomimic | 시연 데이터·정책 학습·저장·평가 | v0.5.0 |
| robosuite | Can 태스크·controller·성공 판정 | 데이터 문서 권장 1.5.1 |
| MuJoCo | 로봇 접촉·물리 시뮬레이션 | robosuite 호환 검증 후 고정 |
| PyTorch | 신경망·GPU 연산 | 서버 CUDA에 맞춰 검증 후 고정 |
| diffusers | noise schedule·DDIM | 0.11.1 |
| huggingface_hub | 모델 도구 의존성 | 0.23.4 |
| transformers | robomimic 의존성 | 4.41.2 |
| h5py | HDF5 데이터 읽기 | 설치 후 고정 |

GPU 서버의 별도 Python 환경에서 설치한다. robomimic은 `pip install -e vendor/robomimic`으로 연결한다. 첫 설치에서 CUDA·렌더링·패키지 호환을 확인한 뒤 실제 환경 목록을 저장한다.

### 데이터

[Can PH low_dim v1.5](https://huggingface.co/datasets/robomimic/robomimic_datasets/tree/main/v1.5/can/ph)를 사용한다. 성공 시연 200개이며 배포 파일은 약 46.9MB다. 같은 시연이 train과 validation에 섞이지 않도록 시연 단위로 나눈다.

데이터와 simulator의 버전은 [공식 호환 안내](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)를 기준으로 맞춘다. 다운로드한 파일의 SHA-256과 사용한 경로를 기록한다.

### 먼저 확인할 것

1. 시연을 읽고 Can 환경에서 재생한다.
2. 관측 2개, 예측 배열 16개, 실행 길이 8개의 시간 정렬을 확인한다.
3. `seq_length=16`, `frame_stack=2`를 명시하고 batch를 검사한다. 공식 JSON 템플릿의 기본값은 1·1이다.
4. 행동 정규화·역변환·시연 경계의 padding을 두 방법에서 맞춘다.
5. 작은 batch에서 학습하고 고정 관측·noise로 저장 전후 출력을 비교한다.
6. 평가 초기 물리 상태를 복원하고 공식 성공 판정과 영상 출력을 확인한다.

Flow는 연속 시간을 float Tensor로 전달한다. UNet에 Python scalar를 주면 정수로 변환되는 경로가 있으므로 확인한다. 모델 규모를 줄일 때는 설정을 실제 생성자에 연결하고 두 모델의 파라미터 수를 비교한다.

### 구현 연결

- `SequenceDataset`: 공통 데이터 로더.
- `ConditionalUnet1D`: 공통 신경망.
- `DiffusionPolicyUNet`: Diffusion 기준 구현.
- Flow 알고리즘: robomimic 등록 체계에 추가하고 학습·평가 진입점에서 모듈을 import한다.
- 평가: `policy_study.cli evaluate`에 checkpoint, K, H, 초기 상태 bank를 전달한다. 학습 seed는 checkpoint에서 읽는다.

[Diffusion 학습 안내](https://robomimic.github.io/docs/tutorials/training_diffusion_policy.html) · [Custom algorithm](https://robomimic.github.io/docs/tutorials/custom_algorithms.html)
