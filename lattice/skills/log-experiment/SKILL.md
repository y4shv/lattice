---
name: log-experiment
description: Record every training or evaluation run in a consistent, comparable layout (config, seed, metrics, notes). Use whenever you run an experiment, sweep or ablation.
---

# Log an experiment

Every run gets its own folder: `experiments/<yyyymmdd>-<short-name>/` containing

| file | content |
|---|---|
| `config.json` | All hyperparameters, dataset version, seed, model name, and the exact command used |
| `metrics.json` | Final metrics as numbers, plus a per-epoch history list |
| `train.log` | Full stdout and stderr of the run |
| `notes.md` | One paragraph: what changed from the previous run and why, and what you conclude |

Rules:
1. Set and record the random seed. Repeat important results with at least three seeds and report mean and spread.
2. Run a smoke test (tiny subset, one epoch) before the full run, and note that you did.
3. Change one thing at a time between runs you intend to compare.
4. After each run, append a row to `experiments/summary.md` (columns: run, change, key metric, seed, status) so all runs can be compared in one place.
5. Never overwrite a previous run's folder; failed runs are kept and marked `status: failed` with the reason.
