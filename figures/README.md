# 논문용 개념도

robomimic Can PH에서 Diffusion + DDIM과 Flow Matching + Euler를 비교하는 방법도 3장이다. 곡선·속도장·환경은 연구 설계를 설명하는 개념도다.

### 생성 명령

```bash
cd /Users/jaeyeon/policy-sampling-study
/Users/jaeyeon/env/bin/python figures/render_figures.py
```

- 일부만 생성: `--only fig1 fig3`. 출력 위치 변경: `--outdir DIR`.
- 결과: `figures/generated/Figure{1,2,3}_*.{svg,pdf,png}`, `captions_ko.md`.
- matplotlib 3.10.6으로 세 그림을 렌더링하고 PNG의 글자·수식·화살표 배치를 확인했다.

### 파일

| 파일 | 역할 |
| --- | --- |
| `figkit.py` | 색, 글꼴 크기, 둥근 상자, 화살표, 16칸 행동 strip, checkpoint 묶음, chunk glyph, Can 개념도, 저장 함수 |
| `render_figures.py` | 그림별·패널별 함수, 한국어 캡션(`CAPTIONS_KO`), 실행 진입점 |
| `generated/` | 생성 결과 |

### 디자인 규칙

- 좌표 단위는 inch다. 축 하나가 전체 artboard를 덮으므로 코드의 위치와 간격이 실제 크기와 같다.
- 크기: Figure 1은 12 × 6.2 in, Figure 2는 11 × 6.6 in, Figure 3은 11 × 7.0 in. 가장 작은 글자는 원본 크기에서 10 pt다. 지면에서 축소하면 글자도 같은 비율로 작아진다. 예를 들어 7 in 폭에 넣으면 11 in 그림의 10 pt는 약 6.4 pt가 된다.
- 색: navy는 공통 구조와 실행 행동, 주황은 Diffusion, teal은 Flow Matching에 쓴다. 회색 칸은 index 0(과거 행동)이고 빈 칸은 실행하지 않는 행동이다.
- 출력: SVG는 `svg.fonttype=none`이라 글자를 편집할 수 있다. PDF는 TrueType 글꼴을 포함한다(`pdf.fonttype=42`). PNG는 300 dpi이며 모든 형식의 배경은 불투명한 흰색이다.
- 글꼴: Arial을 우선 쓰고, 없으면 Helvetica, DejaVu Sans 순서로 대체한다. 수식은 matplotlib 내장 STIX 글꼴이다. SVG를 다른 컴퓨터에서 열 때는 같은 글꼴이 설치되어 있어야 같은 모양으로 보인다.

### 캡션

**Figure 1 — 비교 파이프라인.** 같은 Can PH 시연 200개와 데이터 분할·정규화·UNet 구조로 두 정책의 가중치를 각각 학습한다. 공통 평가기는 한 번에 한 방법의 checkpoint를 실행한다. 관측 2개로 행동 16개를 만들고 index 1부터 H개를 실행한 뒤 다시 관측한다. 같은 초기 장면에서 K와 H를 바꾸고 성공률·실제 NFE·생성 시간을 학습 seed별로 비교한다. 아래 표는 평가 계획이며, 시간은 영상 저장을 끄고 측정한다.

**Figure 2 — Diffusion 정책.** 정규화한 행동 A에 noise ε를 섞고, 관측 c와 이산 noise index n을 조건으로 ε를 예측한다. 가운데 UNet 개념도는 시간축의 down/up 경로, skip 연결, FiLM 조건을 보여준다. 생성은 Gaussian noise에서 K번 DDIM 갱신한 뒤 행동 역변환과 실행 구간 선택을 거친다. 수식은 clipping 전 형태이며 실제 clipping은 checkpoint 설정을 따른다. timestep 격자 규칙은 본평가 전에 확정하고 실제 배열을 기록한다.

**Figure 3 — Conditional Flow Matching.** 학습에서는 독립적인 noise z와 시연 행동 A를 직선으로 보간하고 목표 속도 A−z를 예측한다. 추론에서는 학습된 속도장을 따라 noise를 행동으로 바꾼다. Euler는 간격 1/K마다 모델을 한 번 호출하므로 NFE=K다. 보조 실험은 같은 Flow checkpoint를 사용해 Euler와 RK4의 NFE를 4·8·16으로 맞춘다. RK4 한 step에는 모델 호출 4회가 들어간다. 속도장과 경로는 개념도다.

캡션 원문은 `render_figures.py`의 `CAPTIONS_KO`에 있으며 실행할 때 `generated/captions_ko.md`로도 저장된다.

DDIM의 기본 격자(`diffusers==0.11.1`, `T=100`, `steps_offset=0`)는 K=1에서 `[0]`, K=4에서 `[75,50,25,0]`이다. 본평가 격자를 정하면 Figure 2의 설정 문구도 맞춘다.

Figure 2의 마지막 DDIM 갱신은 `ᾱ_{n_{K+1}}=1`로 두어 예측한 깨끗한 행동을 반환한다(`set_alpha_to_one=True`).

### 변수 사전

| 기호 | 의미 |
| --- | --- |
| `o_s` | 제어 시점 s의 low-dim state 관측 |
| `c = (o_{s-1}, o_s)` | 정책 조건. 관측 2개이며, 첫 시점에는 첫 관측을 반복한다 |
| `A = (a_{s-1}, …, a_{s+14})` | 정규화된 16칸 행동 chunk, 크기 16 × d_a. index 0은 과거 행동이다 |
| `d_a` | 모델 행동 차원 |
| `H` | 한 번의 생성 후 실행하는 행동 수. index 1부터 H까지(Python `1:1+H`). 본실험 8, 보조 실험 2 |
| `K` | sampler 갱신 횟수. DDIM step 또는 Euler step. 1, 4, 8, 16, 50, 100 |
| `NFE` | 생성 1회에서 실제로 측정한 network 호출 수. DDIM·Euler는 K, RK4는 4 × step 수 |
| `θ_D`, `θ_F` | 따로 학습한 Diffusion, Flow 가중치. 방법마다 학습 seed 3개 |
| `n`, `T` | Diffusion의 이산 noise index와 학습 단계 수. 학습에서는 n ~ U{0,…,T−1} |
| `ᾱ_n` | 학습 noise schedule의 누적 신호 계수 |
| `ε`, `ε_θ` | 섞은 Gaussian noise와 그 예측 network |
| `{n_j}` | DDIM이 쓰는 timestep 격자. 실제 값은 실행 metadata의 `sampler_grid`에 기록한다 |
| `Â_j` | DDIM 단계 j에서 예측한 깨끗한 chunk. 공식 설정(`set_alpha_to_one=True`)에서는 마지막 갱신이 이 예측을 반환한다. clipping은 학습 config를 따른다 |
| `z` | 표준 Gaussian 시작점. 학습에서는 A와 독립으로 뽑는다 |
| `t`, `x_t` | Flow의 연속 시간 [0, 1]과 직선 보간점 (1−t)z + tA |
| `v*`, `v_θ` | 목표 속도 A − z와 학습한 속도 network |
| `Δt`, `t_j` | Euler 간격 1/K와 격자 j/K |
| `φ(c)`, `emb(n)` | 관측 encoding과 diffusion index embedding. 합쳐서 FiLM으로 각 block에 넣는다 |

### 사실 근거

- 프로젝트 문서: [`docs/experiments.md`](../docs/experiments.md), [`docs/implementation.md`](../docs/implementation.md)
- 평가 계약과 rollout: [`policy_study/contracts.py`](../policy_study/contracts.py), [`policy_study/adapters.py`](../policy_study/adapters.py), [`policy_study/rollout.py`](../policy_study/rollout.py)
- DDIM 기본 설정과 FiLM 조건: `vendor/robomimic/robomimic/config/diffusion_policy_config.py`, `vendor/robomimic/robomimic/models/diffusion_policy_nets.py`
- Diffusion Policy: <https://diffusion-policy.cs.columbia.edu/>
- Flow Matching: <https://arxiv.org/abs/2210.02747>
- DDIM: <https://arxiv.org/abs/2010.02502>
