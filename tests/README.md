# tests

저장소 루트에서 실행한다.

```bash
python -m unittest discover -s tests -v
```

| 파일 | 확인 내용 |
| --- | --- |
| `test_handoff.py` | EMA 로딩, 행동 선택·역변환, reset 재현, 실제 NFE와 sampler 시간 입력 |
| `test_evaluation.py` | 가짜 환경과 adapter로 관측 history, action 정렬, NFE, episode 기록 확인 |
| `test_boundaries.py` | plugin 출력 검사, simulator 오류, 영상 저장 오류, Diffusion queue와 NFE 계측 |
| `test_metrics_review.py` | 조건 혼합 방지, 학습 seed 분리, paired bootstrap 해석 |
| `test_experiments.py` | `configs/can_eval.json`의 36개 조건, 경로 해석, 실행 전 입력·출력 검사 |
| `test_example_generate.py` | `scripts/example_generate.py`의 입력 검사와 실패 시 출력 보존 |
| `test_policy_models.py` | 임의 가중치로 DDIM의 diffusers step 일치, Euler·Flow loss 정의, 실제 NFE, 반복 출력, checkpoint EMA 로드 |

torch가 필요한 테스트는 torch가 없으면 건너뛴다. 검증 결과는 [검증 상태](../docs/implementation.md#검증-상태)에 정리한다.
