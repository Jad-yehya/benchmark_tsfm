---
name: add-tsradar-dataset
description: Use when adding a dataset to TSRadar (forecasting, classification, anomaly detection or event detection), or when changing what a TSRadar dataset returns (get_data contract, task attribute, meta property, metrics).
---

# Add a dataset to TSRadar

The content lives in the docs. This skill only says what to read, in order.

1. `doc/adding_a_dataset.rst`: licence and overlaps with existing datasets,
   what a dataset defines, what `get_data` returns per task, downloads and
   tests. It is the reference, read it whole.
2. The docstring of `Objective.set_data` in `objective.py` for the exact
   shapes (rendered in `doc/interface.rst`).
3. The `using-benchopt` skill (`add-dataset.md`) for the generic Dataset
   rules: `requirements`, `parameters`, `prepare`, `test_config`.

Before opening the PR, check the three TSRadar rules that agents break most:

- `task` is a class attribute, and `meta` never loads the data.
- No test label or post-cutoff target reaches the training part.
- `Naive` runs on the `debug` version of the dataset.

If the doc is wrong or missing something, fix the doc in the same PR rather
than this skill.
