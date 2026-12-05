---
name: evaluate-model
description: Evaluate a trained model honestly against a baseline on held-out data, with uncertainty and error analysis. Use for any model comparison or final evaluation.
---

# Evaluate a model

1. **Use the right data.** Evaluate on the held-out test split only, never on data used for training or tuning. Touch the test set once per candidate model.
2. **Always have a baseline.** Compare against at least a trivial baseline (majority class, mean prediction, or a simple linear model) and the previous best run.
3. **Pick metrics that match the goal.** Classification with imbalance: precision, recall, F1, PR-AUC, not accuracy alone. Regression: MAE and RMSE, plus error by segment. State the metric the success criteria in `plan.md` refer to.
4. **Quantify uncertainty.** Report the mean and standard deviation across seeds, or a bootstrap confidence interval (1000 resamples) over the test set. A difference smaller than the interval is not a win.
5. **Analyse errors.** Break results down by meaningful slices (class, segment, input length) and list 10 concrete failures with a likely cause for each.
6. **Write it up** in `evaluation.md`: setup, a results table (baseline vs. model, with intervals), error analysis, and a plain statement of whether the success criteria were met and what the remaining risks are.
