"""The benchmark protocols, read from their dataset files, and every
forecasting metric by name."""

import inspect
from pathlib import Path

from benchopt.benchmark import Benchmark

from benchmark_utils.forecasting_metrics import FORECASTING_METRICS, protocol_metrics

_DATASETS = Benchmark(Path(__file__).parents[1]).check_dataset_patterns(
    ["GiftEval", "FEV", "TIME"], class_only=True
)
PROTOCOLS = {p.name: p for p in (inspect.getmodule(D).PROTOCOL for D in _DATASETS)}
METRICS = dict(FORECASTING_METRICS)
for _p in PROTOCOLS.values():
    METRICS |= {m.__name__: m for m in protocol_metrics(_p)}
