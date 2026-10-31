# Handoff 템플릿

`checkpoints/can/{method}_seed{N}/`에 복사해 실제 학습 결과로 채운다. 작업 순서는 [정책 구현 전달 안내](../../docs/policy_inference.md)를 따른다.

| 파일 | 실제 전달 파일 |
| --- | --- |
| `config.json` | 템플릿은 확인용 outline이다. 실제 파일은 학습에 쓴 robomimic config 전체(`config.dump()`, checkpoint의 `ckpt["config"]`와 같은 내용)로 **교체**한다. `fixed`의 값과 일치해야 하고 `fill_in` 항목도 그 안에 들어 있어야 한다. |
| `normalization.json` | checkpoint의 `action_normalization_stats["actions"]`에서 `scale`·`offset`을 배열 차원 그대로 list로 export한다. 마지막 차원은 7이며 `normalized = (raw - offset) / scale`이다. |
| `metadata.json` | `null`을 실제 값으로 채운다. 확인할 수 없는 값은 `null`로 두고 이유를 PR에 적는다. `example.steps`는 4로 고정한다. |

`checkpoint.pth`, `example_input.npz`, `example_output.npz`는 실제 학습과 생성 과정에서 저장한다.
