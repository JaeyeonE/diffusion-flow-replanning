# Policy Sampling Study

Can 태스크에서 Diffusion과 Flow Matching의 생성 횟수, 실행 길이, 성공률을 비교한다.

공식 robomimic을 기반으로 Flow Matching과 공통 평가 코드를 추가한다. 최근 연구에서 관찰한 적은 단계 생성의 효과가 작은 state 기반 정책에서도 나타나는지 살펴보는 수업 프로젝트다.

### 시작하기

```bash
git clone --recurse-submodules https://github.com/JaeyeonE/policy-sampling-study.git
cd policy-sampling-study
```

이미 clone했다면 `git submodule update --init --recursive`로 기반 코드를 받는다.

### 구성

| 경로 | 내용 |
| --- | --- |
| `vendor/robomimic` | v0.5.0으로 고정한 공식 코드 |
| `policy_study` | 공통 정책 연결·초기 상태·rollout·결과 집계 |
| `scripts/setup_env.sh` | GPU 서버의 독립 환경 설치 |
| [docs/setup.md](docs/setup.md) | 환경·데이터·구현 연결 |
| [docs/implementation.md](docs/implementation.md) | 실행 명령·모델 전달 규격·검증 상태 |
| [docs/experiments.md](docs/experiments.md) | 비교 조건·지표·평가 기준 |

### 역할

| 담당 | 범위 | 산출물 |
| --- | --- | --- |
| dvkim (`davinkim03`) | Diffusion·Flow 학습, sampler, 추론 시간 측정 | checkpoint 6개, 설정, 학습 곡선, 시간표 |
| jyheo | Can 환경, rollout, 재계획 비교, 실패 분석 | episode 기록, 성공률 그래프, 비교 영상 |
| 공동 | 데이터·학습량 확정, 결과 해석 | 재현 설정, 보고서 |

### 작업 방법

`main`에서 작업 브랜치를 만들고 PR로 합친다. 정책 작업은 `policy/`, 평가 작업은 `eval/` 접두어를 사용한다. 공통 설정을 바꾸면 이유와 영향을 PR에 적는다. 데이터, checkpoint, 영상은 서버에 두고 경로와 실험 ID를 기록한다.

계획과 결과는 [공용 Notion](https://app.notion.com/p/3fdd0a6df1db8079afe4d8b8b2fdf2d7)에 정리한다.

### 참고

- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- [When One Step Is Enough](https://arxiv.org/abs/2610.30735)
- [Coupling Execution Horizon and Sampling Depth](https://arxiv.org/abs/2610.32102)

기반 코드의 저작권과 사용 조건은 [robomimic LICENSE](vendor/robomimic/LICENSE)에 따른다.
