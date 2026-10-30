# vendor

| 경로 | 역할 |
| --- | --- |
| `robomimic/` | 공식 [robomimic](https://github.com/ARISE-Initiative/robomimic) `v0.5.0` submodule. 데이터 로더, Diffusion Policy, 환경 wrapper, checkpoint 저장을 재사용 |

clone 후 `git submodule update --init --recursive`로 받고, 서버 환경에서는 `pip install -e vendor/robomimic`으로 연결한다. 두 사람이 같은 commit을 사용하며, 변경이 필요하면 patch를 먼저 공유한다.

| 다음 문서 | 내용 |
| --- | --- |
| [docs/setup.md](../docs/setup.md) | 고정 commit, 패키지 기준 |
| [robomimic LICENSE](robomimic/LICENSE) | 저작권과 사용 조건 |
