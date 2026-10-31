# policy_study

학습된 checkpoint를 같은 Can 초기 장면에서 실행하고 성공 여부, NFE, 생성 시간을 기록하는 공통 평가 코드다.

| 파일 | 역할 |
| --- | --- |
| `contracts.py` | `ObsHistory`, `Prediction`, `PolicyAdapter` 규격과 검사, plugin `module:factory` 로드 |
| `handoff.py` | Diffusion·Flow 생성 함수 연결, EMA 확인, 행동 변환, NFE·시간 측정 |
| `adapters.py` | 공식 Diffusion checkpoint용 `DiffusionAdapter`, K·H를 적용한 평가 config, plugin 선택 |
| `rollout.py` | 초기 장면 bank 생성·로드, episode 실행, 영상과 기록 저장, 요약 |
| `metrics.py` | 학습 seed별 집계, 같은 장면의 paired bootstrap 비교 |
| `experiments.py` | `configs/*.json`을 `evaluate` 명령 목록으로 변환하고 순서대로 실행 |
| `cli.py` | `inspect`, `smoke`, `make-bank`, `evaluate`, `summarize`, `compare` 명령 |

Diffusion은 `--plugin policy_study.handoff:diffusion_factory`, Flow는 `--plugin policy_study.handoff:flow_factory`로 연결한다.

| 다음 문서 | 내용 |
| --- | --- |
| [docs/implementation.md](../docs/implementation.md) | CLI 실행 순서, Flow adapter 규격, 결과 읽기 |
| [configs/README.md](../configs/README.md) | 여러 조건 실행 설정 |
