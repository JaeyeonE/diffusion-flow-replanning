# policy_models

Diffusion과 Flow Matching checkpoint를 읽고 normalized action `(B, 16, 7)`을 생성하는 함수다. 두 모듈은 같은 `load_policy`·`generate_actions` 규격을 따른다.

| 파일 | 역할 | 상태 |
| --- | --- | --- |
| `__init__.py` | 관측 key 순서와 차원(`OBS_DIMS`), horizon, action 차원 상수 | 그대로 사용 |
| `diffusion.py` | 공식 `diffusion_policy` checkpoint의 EMA 로드, DDIM 생성 | [x] `load_policy`, `generate_actions` 구현 |
| `flow.py` | Flow checkpoint의 EMA 로드, Euler 적분, 학습 loss | [x] `load_policy`, `generate_actions`, `compute_loss` 구현 |
| `flow_algo.py` | robomimic에 `flow_policy` 등록. Diffusion과 같은 관측 encoder·U-Net·EMA | [x] 추가 |

검증: `tests/test_policy_models.py` (임의 가중치에서 diffusers DDIM step 일치, 실제 NFE = K, 반복 출력 일치, checkpoint의 EMA 사용). 학습 명령은 [학습과 전달 파일 생성](../docs/policy_inference.md#학습과-전달-파일-생성)에 있다.

H개 선택, normalization 역변환, simulator 실행은 jyheo의 adapter가 담당한다.

| 다음 문서 | 내용 |
| --- | --- |
| [docs/policy_inference.md](../docs/policy_inference.md) | 함수 규격, checkpoint 요구사항, 실행 순서 |
| [scripts/example_generate.py](../scripts/example_generate.py) | 구현한 함수로 K=4 예시 출력 생성과 재현 확인 |
