# Replanning sweep

The reported comparison uses both horizons for every task, policy, training seed and sampling depth. See the [reproduction commands](experiments.md) and the [Hawk execution layout](hawk.md).

## Two-GPU split (1105_replanning-budget)

`gpu0_transport` runs Transport on a second GPU on the baseline host. Set `TRANSPORT_GPU_UUID` to that GPU's full UUID from `nvidia-smi -L`.

```bash
python scripts/prepare_replanning.py \
  --baseline-dir "$BASELINE_DIR" \
  --checkpoint-inventory "$CHECKPOINT_INVENTORY" \
  --source-manifest "$SOURCE_MANIFEST" \
  --validation-bank-dir "$VALIDATION_BANK_DIR" \
  --source-root "$SOURCE_ROOT" \
  --baseline-host "$BASELINE_HOST" --baseline-gpu-name "$BASELINE_GPU_NAME" \
  --worker gpu0_transport --transport-gpu-uuid "$TRANSPORT_GPU_UUID" \
  --write-plan "$EXPERIMENTS/gpu0_transport/1105_replanning-budget"
```

Use the flag for `gpu0_transport` only. The other workers take the baseline GPU UUID from the source manifest. At launch, the worker checks its recorded UUID against the allocation and `CUDA_VISIBLE_DEVICES`.

Older `gpu0_transport` plans without `transport_gpu_uuid` still load. They use the UUID in their own `execution_hardware`, and their host and GPU model must still equal the baseline.
