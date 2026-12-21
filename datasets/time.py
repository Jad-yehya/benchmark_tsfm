"""TIME forecasting benchmark (ICML 2026, arXiv 2602.12147), CC BY-NC 4.0.

Data come from the HF repo ``Real-TSF/TIME`` (``<Dataset>/<freq>`` arrow
files). Tasks come from ``src/timebench/config/datasets.yaml`` in
github.com/zqiao11/TIME at :data:`TIME_CONFIG_SHA`. ``dataset_name`` is one
of its 50 configs and ``term`` one of short, medium and long. Each config
sets a ``test_length`` and the ``prediction_length`` of the terms it
defines. ``skip`` drops undefined pairs, so ``term=all`` runs 98 tasks.

The test split reproduces upstream ``Dataset.test_data``. The test region is
the last ``test_length`` steps, and ``floor(test_length / prediction_length)``
windows are laid out forward from it, ``cutoff_w = T - test_length + w *
prediction_length``. Leftover end steps are never scored. ``X_train`` is
everything before the test region, the same for every term.

Multivariate targets are transposed to ``(T, C)``, and every variate is a
target. NaN are imputed and marked in ``nan_mask``, as in the other
forecasting datasets. ``seasonality`` is the gluonts rule, as upstream. The
``time_*`` parity metrics and their evidence are in :ref:`forecasting-metrics`.
"""

import urllib.request
from pathlib import Path

import numpy as np
from benchopt import BaseDataset, config

from benchmark_utils.covariates import Covariates
from benchmark_utils.download_hf import snapshot_hf_files
from benchmark_utils.forecasting_metrics import (
    FORECASTING_METRICS,
    protocol_metric_names,
)
from benchmark_utils.forecasting_constants import gluonts_seasonality
from benchmark_utils.windowing import impute_nan


# ---------------------------------------------------------------------------
# Task table — the upstream ``datasets.yaml`` (50 configs, 98 tasks),
# pinned to a commit of github.com/zqiao11/TIME. Fetched once, stored
# under benchopt's data path by ``prepare`` (or on first use, e.g. when
# expanding ``dataset_name=all``).
# ---------------------------------------------------------------------------
_HF_REPO = "Real-TSF/TIME"
TIME_CONFIG_SHA = "6d3ba1150dfe8e551bc280cba2971bdb276f4f6b"
_TASK_YAML_URL = (
    "https://raw.githubusercontent.com/zqiao11/TIME/"
    f"{TIME_CONFIG_SHA}/src/timebench/config/datasets.yaml"
)
_tasks_cache: "dict[str, dict] | None" = None

TIME_TERMS: tuple[str, ...] = ("short", "medium", "long")


def _task_yaml_path() -> Path:
    # SHA in the filename so bumping the pin invalidates the cached copy.
    name = f"datasets-{TIME_CONFIG_SHA[:12]}.yaml"
    return Path(config.get_data_path(key="time")) / name


def _download_task_yaml(path: Path):
    """Fetch the pinned upstream ``datasets.yaml`` to ``path``."""
    with urllib.request.urlopen(_TASK_YAML_URL, timeout=60) as resp:
        content = resp.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def _parse_task_yaml(path: Path) -> "dict[str, dict]":
    """Parse ``datasets.yaml`` into ``{dataset_name: spec}``.

    ``spec`` is ``{"test_length": int, "terms": {term: prediction_length}}``,
    where ``terms`` holds only the terms the config defines.
    """
    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f)["datasets"]
    return {
        name: dict(
            test_length=int(entry["test_length"]),
            terms={
                term: int(entry[term]["prediction_length"])
                for term in TIME_TERMS
                if term in entry
            },
        )
        for name, entry in raw.items()
    }


def _tasks() -> "dict[str, dict]":
    """dataset_name → task spec (disk-cached, see :func:`_parse_task_yaml`)."""
    global _tasks_cache
    if _tasks_cache is None:
        yaml_path = _task_yaml_path()
        if not yaml_path.exists():
            _download_task_yaml(yaml_path)
        _tasks_cache = _parse_task_yaml(yaml_path)
    return _tasks_cache


def _window_cutoffs(
    T: int, test_length: int, prediction_length: int, n_windows=None
) -> "list[int]":
    """Upstream TIME test cutoffs for a series of length ``T``.

    Windows are non-overlapping and laid out forward from
    ``T - test_length``. There are ``floor(test_length /
    prediction_length)`` of them, so any remainder at the series end is
    left unscored. ``n_windows`` keeps the first ``n`` of them.
    """
    max_windows = test_length // prediction_length
    if max_windows < 1:
        raise ValueError(
            f"prediction_length ({prediction_length}) exceeds the TIME "
            f"test_length ({test_length})."
        )
    n = max_windows if n_windows is None else int(n_windows)
    if not 1 <= n <= max_windows:
        raise ValueError(
            f"n_windows must be in [1, {max_windows}] for test_length="
            f"{test_length} and prediction_length={prediction_length}; "
            f"got {n_windows}."
        )
    start = T - test_length
    return [start + w * prediction_length for w in range(n)]


def _build_time_splits(
    series: "list[np.ndarray]",
    test_length: int,
    prediction_length: int,
    n_windows=None,
    debug: bool = False,
) -> dict:
    """Train/test split fields of the forecasting data dict, using
    upstream TIME windows (see :func:`_window_cutoffs`).

    ``X_train`` is each series up to ``T - test_length``. Series with no
    history before the test region are dropped. NaN are imputed and
    marked in ``nan_mask``, and ``y_train`` is ``None``, as in
    :func:`benchmark_utils.windowing.build_forecasting_data`.
    """
    X_train, X_test, cutoff_indexes, y_test, nan_mask = [], [], [], [], []
    for ts in series:
        T = ts.shape[0]
        if T - test_length < 1:
            continue
        cutoffs = _window_cutoffs(
            T, test_length, prediction_length, 1 if debug else n_windows
        )
        nan_mask.append(np.isnan(ts))
        ts = impute_nan(ts, T - test_length)
        X_train.append(ts[: T - test_length])
        X_test.append(ts)
        cutoff_indexes.append(cutoffs)
        y_test.append(np.stack([ts[c : c + prediction_length] for c in cutoffs]))

    if not X_test:
        raise ValueError(
            f"All series are shorter than the TIME test_length ({test_length})."
        )
    data = dict(
        X_train=X_train,
        y_train=None,
        X_test=X_test,
        y_test=y_test,
        cutoff_indexes=cutoff_indexes,
    )
    if any(m.any() for m in nan_mask):
        data["nan_mask"] = nan_mask
    return data


def _read_arrow(files: "list[str]"):
    """Concatenate HF-written arrow files (IPC streams) into one table."""
    import pyarrow as pa

    tables = []
    for f in files:
        with pa.memory_map(f) as source:
            tables.append(pa.ipc.open_stream(source).read_all())
    return pa.concat_tables(tables)


def _target_to_series(target) -> "list[np.ndarray]":
    """Decode an arrow ``target`` column into ``(T, C)`` float32 series.

    Univariate entries (``List[float]``) become ``(T, 1)``; multivariate
    ones (``List[List[float]]``, shape ``(C, T)``) are transposed to
    ``(T, C)``. Decoding goes through flat arrow buffers, not Python
    floats, and nulls become NaN.
    """
    import pyarrow as pa

    series_list = []
    for chunk in target.chunks:
        for entry in chunk:
            values = entry.values
            if pa.types.is_list(values.type) or pa.types.is_large_list(values.type):
                n_variates = len(values)
                flat = values.flatten().to_numpy(zero_copy_only=False)
                arr = flat.astype(np.float32).reshape(n_variates, -1).T  # (T, C)
            else:
                arr = values.to_numpy(zero_copy_only=False)
                arr = arr.astype(np.float32).reshape(-1, 1)  # (T, 1)
            series_list.append(arr)
    return series_list


class Dataset(BaseDataset):
    """TIME forecasting dataset (loaded from HF Real-TSF/TIME).

    Parameters
    ----------
    dataset_name : str
        One of the 50 ``<Dataset>/<freq>`` configs of the upstream
        ``datasets.yaml``, e.g. ``"NE_China_Wind/H"``. See
        ``benchopt info -v``.
    term : str
        ``"short"`` / ``"medium"`` / ``"long"``. Terms the config does
        not define are skipped.
    prediction_length : int or None
        Explicit override. ``None`` → the term's ``prediction_length``
        from ``datasets.yaml``.
    n_windows : int or None
        ``None`` → upstream ``floor(test_length / prediction_length)``
        windows. An int keeps only the first ``n_windows`` of them.
    max_series : int or None
        Optional cap on the number of series.
    debug : bool
        If True, keep only the first 5 series and a single window.
    """

    name = "TIME"
    task = "forecasting"

    requirements = ["pip::huggingface-hub", "pip::pyarrow", "pip::pyyaml"]

    parameters = {
        "dataset_name": ["NE_China_Wind/H"],
        "term": ["short"],
        "prediction_length": [None],
        "n_windows": [None],
        "max_series": [None],
        "debug": [False],
    }

    # ``prepare()`` depends on ``dataset_name`` only — ``term`` and the
    # other knobs shape the in-memory view, not the downloaded files.
    prepare_cache_ignore = (
        "term",
        "prediction_length",
        "n_windows",
        "max_series",
        "debug",
    )

    @classmethod
    def get_all_parameter_values(cls, name):
        if name == "dataset_name":
            return sorted(_tasks())
        if name == "term":
            return list(TIME_TERMS)
        return None

    def prepare(self):
        """Fetch the task yaml and pre-download the arrow file for this
        config into HF's cache."""
        _tasks()
        self._snapshot()

    def _snapshot(self) -> "list[str]":
        """Snapshot-download the arrow files for this config and return
        their local paths (cache-first, see ``snapshot_hf_files``)."""
        return snapshot_hf_files(_HF_REPO, self.dataset_name, "data-*.arrow")

    def skip(self):
        reason = None
        spec = _tasks().get(self.dataset_name)
        if spec is not None and self.term not in spec["terms"]:
            reason = (
                f"non-canonical TIME combo: {self.dataset_name!r} does not "
                f"define term {self.term!r} in datasets.yaml"
            )
        return reason

    def get_data(self):
        spec = _tasks().get(self.dataset_name)
        if spec is None:
            raise ValueError(
                f"Unknown TIME dataset {self.dataset_name!r}. See "
                "`benchopt info -v` for valid choices."
            )
        arrow_files = self._snapshot()
        if not arrow_files:
            raise ValueError(
                f"No Arrow file found for TIME dataset {self.dataset_name!r}."
            )
        table = _read_arrow(arrow_files)

        # Slice the Arrow table (zero-copy) before decoding anything.
        n_keep = 5 if self.debug else self.max_series
        if n_keep is not None:
            table = table.slice(0, int(n_keep))
        if table.num_rows == 0:
            raise ValueError(f"TIME dataset {self.dataset_name!r} returned 0 series.")

        # Every series in a TIME config shares the same freq.
        pandas_freq = table.column("freq")[0].as_py()

        pred_len = self.prediction_length
        if pred_len is None:
            pred_len = spec["terms"][self.term]

        return dict(
            **_build_time_splits(
                _target_to_series(table.column("target")),
                test_length=spec["test_length"],
                prediction_length=pred_len,
                n_windows=self.n_windows,
                debug=self.debug,
            ),
            covariates=Covariates(),  # TIME has no exogenous covariates
            task="forecasting",
            metrics=[*FORECASTING_METRICS, *protocol_metric_names("time")],
            prediction_length=pred_len,
            freq=pandas_freq,
            seasonality=gluonts_seasonality(pandas_freq),
        )
