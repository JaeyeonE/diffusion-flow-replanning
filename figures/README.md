# 논문용 개념도

robomimic Can PH에서 Diffusion과 Flow Matching을 비교하는 연구 개념도다.

### 생성 명령

matplotlib을 설치한 환경에서 저장소 루트를 기준으로 실행한다.

```bash
python figures/render_figures.py
```

- 일부만 생성: `--only fig1 fig3` (출력 위치 변경: `--outdir DIR`)
- 생성 결과: `figures/generated/Figure{1,2,3}_*.{svg,pdf,png}`, `captions_ko.md`
- 렌더링 환경: matplotlib 3.10.6

### 관련 파일

| 파일 | 역할 |
| --- | --- |
| `figkit.py` | 색상, 글꼴 크기, 둥근 상자, 화살표, 16칸 action strip, checkpoint 묶음, chunk glyph, Can 개념도, 저장 함수 |
| `render_figures.py` | 그림 및 패널별 렌더링 함수, 한국어 캡션(`CAPTIONS_KO`), 실행 진입점 |
| `generated/` | 생성 결과 (SVG, PDF, PNG) |
| [generated/captions_ko.md](generated/captions_ko.md) | 그림별 한국어 캡션 (실행 시 자동 생성) |

### 그림 규격

| 그림 | 크기 (in) | 주요 내용 |
| --- | --- | --- |
| Figure 1 | 12 × 6.2 | 비교 파이프라인 (Can PH 시연 200개, 공통 평가기, K·H 계획) |
| Figure 2 | 11 × 6.6 | Diffusion 정책 (UNet, DDIM 갱신, FiLM 조건) |
| Figure 3 | 11 × 7.0 | Conditional Flow Matching (속도장, Euler 및 RK4 적분) |

| 항목 | 설정 규칙 |
| --- | --- |
| 좌표 단위 | inch (축 하나가 전체 artboard를 덮어 코드의 위치·간격이 실제 크기와 일치) |
| 최소 글자 크기 | 원본 기준 10 pt (지면 축소 시 비율 유지, 예: 7 in 폭 축소 시 약 6.4 pt) |
| 색상 | Navy(공통 구조·실행 action), 주황(Diffusion), Teal(Flow Matching), 회색(index 0 과거 action), 빈 칸(미실행) |
| 출력 포맷 | SVG(`svg.fonttype=none`, 글자 편집 가능), PDF(`pdf.fonttype=42`, TrueType 글꼴 포함), PNG(300 dpi, 흰색 불투명 배경) |
| 글꼴 | 기본 Arial (대체: Helvetica, DejaVu Sans), 수식 STIX |

### 상세 설명 및 근거

캡션은 [captions_ko.md](generated/captions_ko.md), 기호 설명은 [notation.md](notation.md)에 있다. 캡션을 수정할 때는 `render_figures.py`의 `CAPTIONS_KO`를 바꾸고 다시 생성한다.

- DDIM 기본 격자(`diffusers==0.11.1`, `T=100`, `steps_offset=0`): K=1에서 `[0]`, K=4에서 `[75,50,25,0]`. 최종 갱신은 `set_alpha_to_one=True`(`ᾱ_{n_{K+1}}=1`)로 clean action 반환.

| 분류 | 링크 / 경로 |
| --- | --- |
| 프로젝트 설계 및 구현 | [`docs/experiments.md`](../docs/experiments.md), [`docs/implementation.md`](../docs/implementation.md) |
| 평가 규격 및 rollout | [`policy_study/contracts.py`](../policy_study/contracts.py), [`policy_study/adapters.py`](../policy_study/adapters.py), [`policy_study/rollout.py`](../policy_study/rollout.py) |
| robomimic 설정 | `vendor/robomimic/robomimic/config/diffusion_policy_config.py`, `vendor/robomimic/robomimic/models/diffusion_policy_nets.py` |
| 관련 연구 | [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/), [Flow Matching](https://arxiv.org/abs/2210.02747), [DDIM](https://arxiv.org/abs/2010.02502) |
