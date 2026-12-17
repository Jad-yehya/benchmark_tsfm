---
name: add-tsfm-model
description: Use when adding a time series foundation model (or a baseline) to TSRadar as a solver, or when changing which tasks a TSRadar solver supports or how it is adapted to a task (BaseTSFMSolver, forecast_batch / embed_batch / time_embed_batch, build_adapter, leakage check).
---

# Add a model to TSRadar

The content lives in the docs; this skill only says what to read, in order.

1. `doc/adding_a_model.rst`: what a solver implements, the closest solver
   to copy, which adapter each task gets, and how to test. It is the
   reference, read it whole.
2. The `using-benchopt` skill (`add-solver.md`) for the generic Solver
   rules: `requirements`, `parameters`, `skip`, `test_config`.
3. The solver you copy, and `benchmark_utils/base_solver.py` for the exact
   signatures.

Before opening the PR, check the three TSRadar rules that agents break most:

- no per-model adapter: override `build_adapter` only if the model is
  itself the predictor, and justify it in the PR;
- `leakage` is 0 on a forecasting debug run;
- `skip()` reads `self.dataset_.task` and `meta`, without loading data.

If the doc is wrong or missing something, fix the doc in the same PR rather
than this skill.
