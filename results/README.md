# Results

| File | Contents |
| --- | --- |
| [`episodes.csv.gz`](episodes.csv.gz) | 20,100 test rollouts with condition, scene and seed identifiers, outcome, termination, network evaluations, and summed generation time in seconds |
| [`action-probe.csv.gz`](action-probe.csv.gz) | Per-call action statistics from the 30 checkpoints on validation scenes |
| [`sampling-replanning.json`](sampling-replanning.json) and [`followup.json`](followup.json) | Archived task means, bootstrap intervals and diagnostics used for the report |
| [`scene-banks.tar.gz`](scene-banks.tar.gz) | 50 test and 50 validation resets per task from the original runs, with portable asset paths |
| [`checkpoint-sha256.txt`](checkpoint-sha256.txt) | Hashes of the original 30 checkpoint files |

Run `python3 report/check_results.py` from the repository root to check the headline means against the episode and probe records. See the [paper and figure commands](../report/README.md) for the archived bootstrap results and their plots.
