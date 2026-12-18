# TSRadar: notes for coding agents

TSRadar is a [benchopt](https://benchopt.github.io) benchmark of time series
foundation models (TSFMs) on four tasks: forecasting, classification,
anomaly detection and event detection. It backs a community position paper
on TSFM evaluation, so a fair comparison across models matters more than the
best score of any one model.

## First, the benchopt skill

The benchopt mechanics (Dataset / Solver / Objective classes, `requirements`,
`test_config`, runs, caching, Slurm, results) are covered by the
`using-benchopt` skill. Install it with `benchopt sync-skills` and read it
before editing a component or launching a run. Do not edit the synced copy.

This file and the skills below only cover what is specific to TSRadar.

## How TSRadar is organised

- **Tasks, datasets, models.** Each dataset serves one task. A dataset, or a
  suite of datasets such as Monash or UCR, is usually one axis of the radar,
  and models get an Elo score per axis. A new dataset is worth adding when
  it brings an axis the radar lacks (domain, modality, task, fresh data).
- **Generalist models first.** TSRadar mostly targets foundation models
  that can cope with many tasks. A model implements generic capabilities
  (forecast, embed a series, embed each time step), and the benchmark
  derives every task from them with the same adapters for all models. A
  model that only fits one task is welcome as a baseline, not as the norm.
- **Where to read.** `doc/adding_a_model.rst` and `doc/adding_a_dataset.rst`
  explain both sides. The docstrings of `Objective.set_data` and
  `evaluate_result` give the exact data contract, rendered in
  `doc/interface.rst`. `benchmark_utils/base_solver.py` holds the default
  adapters.

## Rules that are easy to break

Details are in the two docs above. In short:

- Models implement capabilities, not tasks: no per-model adapter.
- Forecasters read only `x[:cutoff]`. The leakage probe disqualifies the
  others.
- `skip()` avoids loading data: datasets expose `task` and `meta` for it.
- `requirements` use version bounds, not exact pins.

## Development loop

Set up the environment as in the Development section of `README.rst`.
Then run `benchopt test . --skip-install` and a smoke run on a `debug`
dataset (`benchopt run . -s <Solver> -d "Monash[debug=True]" -n 1`), and
check that the `leakage` column is 0.

## Working with the community

- Say what you work on before starting (Discord, or the todo of the paper's
  `CONTRIBUTING.md`), and open a **draft PR early**.
- Small PRs, one model, dataset or fix each. Titles start with `ENH`, `FIX`,
  `DOC`, `MNT` or `PERF`.
- A human reviews every PR: explain choices in the description, do not just
  paste agent output.
- Never commit results (`outputs/`, caches) or credentials.

## Skills in this repo

In `.agents/skills/` (also visible to Claude Code through `.claude/skills/`):

- `add-tsfm-model`: add a model as a solver.
- `add-tsradar-dataset`: add a dataset to one of the four tasks.
