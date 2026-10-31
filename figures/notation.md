# 그림의 기호

| 기호 | 의미 |
| --- | --- |
| `o_s` | 제어 시점 s의 low-dim state 관측 |
| `c = (o_{s-1}, o_s)` | 정책 조건. 관측 2개이며, 첫 시점에는 첫 관측을 반복한다 |
| `A = (a_{s-1}, …, a_{s+14})` | normalized 16칸 행동 chunk, 크기 16 × d_a. index 0은 과거 행동이다 |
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
| `φ(c)`, `emb(n)` | 관측 encoding과 Diffusion index embedding. 합쳐서 FiLM으로 각 block에 넣는다 |

