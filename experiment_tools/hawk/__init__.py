"""1106_replanning-hawk: fresh paired H8/H2 evaluation by two single-GPU workers in one Slurm job.

    stages   experiment id, worker task partition, Slurm request, designs and coverage check
    config   input config JSON (paths, interpreter, sources) and CPU-only preflight
    slurm    Slurm task environment, scontrol job record and allocation record
    profile  allocated GPU UUID via PyTorch device 0 + nvidia-smi, runtime and CPU affinity
    worker   one srun task: lock, probe, plan create/verify, stages through the paired engine
    report   per-worker reports and the overall success-rate aggregate after coverage checks
    cli      prepare / worker / status / analyze commands (scripts/hawk_replanning.py)
"""
