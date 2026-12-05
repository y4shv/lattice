---
name: profile-data
description: Profile a tabular dataset (CSV, TSV, Parquet, JSON lines) before modelling - schema, missing values, duplicates, target balance and leakage hints. Use for any dataset discovery or exploratory analysis task.
---

# Profile data

```bash
.venv/bin/python .claude/skills/profile-data/scripts/profile.py <path> [--target <column>]
```

The script prints a Markdown report: shape, column types, missing-value counts, duplicate rows, numeric summaries, the most frequent values of text columns, and, with `--target`, the class balance or target distribution plus columns that predict the target suspiciously well (possible leakage).

Then, for `dataset_description.md`:
1. Paste the report and add your reading of it: what each column means, which look unusable, and what to clean.
2. For non-tabular data (images, audio, text corpora, PDFs), count files, show size and format distributions, and inspect a handful of samples by hand instead.
3. Save any plots under `eda/` and link them from the description.
4. Flag leakage, bias and split risks explicitly (time ordering, repeated entities, near-duplicates across splits).
