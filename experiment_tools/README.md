# 실험 실행과 분석

실험 조건을 정하고, 평가를 실행하고, 결과를 검증한다. Policy와 simulator rollout은 `policy_models/`, `policy_study/`에서 담당한다.

| 위치 | 역할 |
| --- | --- |
| `design.py` | 공통 task·method·seed·K·H·episode 설정 |
| `common.py` | 파일 읽기·저장, hash, 경로 검사 |
| `baseline.py` | 기존 결과·checkpoint·bank·평가 코드 검증 |
| `evaluation.py` | 평가 명령, output 검사, log 경로와 실행 lock |
| `aga/` | AGA 실험의 단계, 계획과 실행 |
| `paired/` | H8·H2 비교의 공통 조건, 계획, 실행 검사와 보고서 |
| `h200/` | H200 환경 확인, 계획, 실행과 분석 연결 |
| `hawk/` | Hawk Slurm worker 분담, config, GPU UUID·`scontrol` 확인, worker별·전체 분석 |
| `analysis/` | 결과 읽기, 비교 조건 검증, 통계와 보고서 저장 |

### 어디를 수정할까?

| 변경할 내용 | 파일 |
| --- | --- |
| 공통 비교 조건 | `design.py` |
| H8·H2 단계와 조건 matrix | `paired/spec.py` |
| 계획 생성과 검증 | `paired/plan.py` |
| 실행 순서와 재개 조건 | `paired/launch.py` |
| H200 GPU·runtime 확인 | `h200/profile.py` |
| Hawk worker 분담과 Slurm 요청 | `hawk/stages.py` |
| Hawk GPU UUID·할당 확인 | `hawk/profile.py`, `hawk/slurm.py` |
| 성공률·비용 계산 | `analysis/stats.py` |
| 시간 비교 근거 검증 | `analysis/evidence.py` |
| 결과표와 JSON 저장 | `analysis/report.py` |

실행 명령은 [scripts 안내](../scripts/README.md), 현재 실험 설정은 [Hawk 안내](../docs/hawk.md)에 있다.
