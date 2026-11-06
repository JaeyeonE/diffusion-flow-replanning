# tests

저장소 루트에서 실행한다.

```bash
python -m unittest discover -s tests -v
```

| 파일 | 확인 내용 |
| --- | --- |
| `test_h200_replanning.py` | H200 전체 matrix, 경로 이전, 원본 hash, 실행 환경, 단계별 실행과 분석 통합, 이전 계획 구성과의 동치 |
| `test_h200_metrics.py` | H200 H8 baseline과 실제 결과 hash·GPU·runtime·CPU affinity의 일치 |
| `test_handoff.py` | EMA 로딩, 행동 선택·역변환, reset 재현, 실제 NFE와 sampler 시간 입력 |
| `test_evaluation.py` | 가짜 환경과 adapter로 관측 history, action 정렬, NFE, episode 기록 확인 |
| `test_boundaries.py` | plugin 출력 검사, simulator 오류, 영상 저장 오류, Diffusion queue와 NFE 계측 |
| `test_metrics_review.py` | 조건 혼합 방지, 학습 seed 분리, paired bootstrap 해석 |
| `test_experiments.py` | `configs/can_eval.json`의 36개 조건, 경로 해석, 실행 전 입력·출력 검사 |
| `test_example_generate.py` | `scripts/example_generate.py`의 입력 검사와 실패 시 출력 보존 |
| `test_policy_models.py` | 임의 가중치로 DDIM의 diffusers step 일치, Euler·Flow loss 정의, 실제 NFE, 반복 출력, checkpoint EMA 로드 |
| `test_replanning.py` | H=2 평가 조건, 입력 hash, stage별 실행 순서, 중단 후 재개, GPU 할당 기간 검사 |
| `test_replanning_metrics.py` | H=2·H=8 결과 연결, seed별 성공률·비용 집계, paired 비교, 시간 측정 근거 검사 |

2026-11-06 리팩토링 검증에서는 170개가 통과했고, robomimic·h5py 등 dependency가 필요한 9개는 건너뛰었다. H200 실행 테스트 23개와 분석 테스트 6개를 포함한다. Synthetic input과 fake evaluator로 전체 흐름을 확인하고, 기존 계획·profile probe·분석 결과와 일치하는지 대조했다.

로컬 검증은 Python 3.12에서 수행했다. Wheel 생성과 외부 폴더에서의 import를 확인했으며, 실제 설치 대상인 Python 3.10·3.11 환경과 GPU 실행은 pod에서 검증한다.

torch가 필요한 테스트는 torch가 없으면 건너뛴다. 검증 결과는 [검증 상태](../docs/implementation.md#검증-상태)에 정리한다.

추가 task 검증은 `test_multitask.py`와 `test_transport_models.py`에 있다. 전자는 task별 shape, train/valid 통계 공유, CLI horizon, task별 평가 matrix를 검사한다. 후자는 실제 Transport Diffusion·Flow를 CPU에서 구성해 finite loss, EMA checkpoint round-trip, 14-D adapter 출력을 확인한다. 2026-11-01 aga01 환경에서 기존·추가 task 테스트 72개와 실제 Transport 테스트 2개가 모두 통과했다. Skip은 0개이며 학습 optimizer update는 수행하지 않는다.
