"""1106_replanning-h200: fresh paired H8/H2 evaluation on one allocated H200.

    stages   experiment id, stages and condition matrix (fixed)
    profile  physical GPU, runtime and CPU affinity profile of the pod
    plan     plan built from the verified baseline and the shared design; plan loading
    launch   input/receipt/allocation gates, condition audit and stage execution
    report   re-audit and same-environment evidence before the offline analysis
    cli      probe / prepare / run / analyze commands (scripts/h200_replanning.py)
"""
