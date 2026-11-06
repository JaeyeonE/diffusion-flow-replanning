# scripts

저장소 루트에서 실행한다.

| 파일 | 역할 | 예시 |
| --- | --- | --- |
| `h200_replanning.py` | H200 환경 기록, H8·H2 평가와 결과 분석 | [H200 실행](../docs/h200.md) |
| `hawk_replanning.py` | Hawk 제출 전 점검, Slurm worker 실행, 진행 확인, worker별·전체 분석 | [Hawk 실행](../docs/hawk.md) |
| `setup_env.sh` | Linux GPU 서버에 `.venv` 생성, 패키지 설치, 선택적으로 Can 데이터 다운로드, `logs/`에 기록 | [서버 설치](../docs/implementation.md#서버-설치) |
| `example_generate.py` | `policy_models`로 고정 입력에서 K=4 action 생성, `--reference`로 재현 확인 | [실행 순서](../docs/policy_inference.md#실행-순서) |
| `train_policy.py` | Diffusion(`diffusion_policy`)·Flow(`flow_policy`)를 공통 설정으로 학습 | [학습과 전달 파일 생성](../docs/policy_inference.md#학습과-전달-파일-생성) |
| `export_handoff.py` | 학습 checkpoint를 handoff 디렉터리로 복사하고 config·normalization·metadata JSON 생성 | 같은 절 |
| `smoke_checkpoint.py` | 임의 초기 가중치의 공식 Diffusion checkpoint로 저장·복원과 추론 연결 점검 | [checkpoint 연결 점검](../docs/implementation.md#checkpoint-연결-점검) |
| `run_experiments.py` | `configs/*.json`의 조건 목록 출력, `--execute`로 순서대로 평가 | [configs/README.md](../configs/README.md) |
| `prepare_replanning.py` | H=2 실험 입력 확인과 GPU별 계획 생성 | [Replanning 실행](../docs/replanning.md) |
| `run_replanning.py` | GPU별 사전 점검과 본 평가 실행 | [Replanning 실행](../docs/replanning.md) |
| `analyze_replanning.py` | 두 worker 결과 집계와 H별 성공률·비용 비교 | [결과 분석](../docs/replanning.md#결과-분석) |

Replanning 관련 네 파일은 실행 진입점만 담는다. 구현은 `experiment_tools/`에 있다.

| 진입점 | 구현 |
| --- | --- |
| `prepare_replanning.py`, `run_replanning.py` | `experiment_tools/aga/` (`stages`, `plan`, `launch`) |
| `h200_replanning.py` | `experiment_tools/h200/` (`stages`, `profile`, `plan`, `launch`, `report`, `cli`) |
| `hawk_replanning.py` | `experiment_tools/hawk/` (`stages`, `config`, `slurm`, `profile`, `worker`, `report`, `cli`) |
| 두 진입점의 공통 실행 엔진 | `experiment_tools/paired/` (`spec`, `plan`, `launch`, `report`) |
| `analyze_replanning.py` | `experiment_tools/analysis/` (기존 `policy_study.replanning_metrics` import 경로 유지) |

공통 task·method·seed·K·H·episode 설정은 `experiment_tools/design.py` 한 곳에서 정의한다.
