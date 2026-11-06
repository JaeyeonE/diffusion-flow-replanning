# docs

| 문서 | 읽는 사람 | 내용 |
| --- | --- | --- |
| [h200.md](h200.md) | 공동 | H200 파일 이전, 환경 확인, H8·H2 평가와 분석 |
| [hawk.md](hawk.md) | 공동 | Hawk A100 두 장, Slurm job 하나의 worker별 H8·H2 평가와 분석 |
| [policy_inference.md](policy_inference.md) | dvkim | 작업 브랜치, 함수 규격, checkpoint 요구사항, K=4 예시 생성 순서 |
| [implementation.md](implementation.md) | jyheo | 검증 상태, 서버 설치, 평가 CLI 순서, Flow adapter 규격, 공통 handoff adapter(`policy_study.handoff`), 결과 읽기 |
| [setup.md](setup.md) | 공동 | robomimic 버전, 패키지, 데이터, 구현 연결 |
| [experiments.md](experiments.md) | 공동 | 비교 조건, 지표, 평가 기준 |
| [replanning.md](replanning.md) | 공동 | GPU별 task 분담, H=2·8 비교, 실행 명령과 결과 분석 |

실행·분석 스크립트의 구현 위치는 [scripts/README.md](../scripts/README.md)에 정리했다. handoff 파일 형식은 [templates/handoff/README.md](../templates/handoff/README.md), 실행 조건 설정은 [configs/README.md](../configs/README.md)에 있다.
