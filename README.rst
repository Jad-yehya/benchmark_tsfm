Benchmark for Time Series Foundation Models (TSFM)
==================================================
|Build Status| |Python 3.12+|

This benchmark evaluates the performance of various time series foundation models (TSFM) on a range of datasets and tasks. It is built using the `benchopt` framework, which provides a standardized way to compare different solvers and algorithms on a common set of problems.

The goal is to provide a benchmark that evaluate the models on:

- Classification
- Forecasting
- Anomaly Detection
- Event Detection

With diverse modalities (univariate, multivariate, EEG, etc.) and varying sequence lengths.

Install
--------

This benchmark can be run using the following commands:

.. code-block::

   $ pip install -U benchopt
   $ git clone https://github.com/benchopt/benchmark_tsfm
   $ benchopt run benchmark_tsfm

Apart from the problem, options can be passed to ``benchopt run``, to restrict the benchmarks to some solvers or datasets, e.g.:

.. code-block::

	$ benchopt run benchmark_tsfm -s solver1 -d dataset2 --max-runs 10 --n-repetitions 10


Use ``benchopt run -h`` for more details about these options, or visit https://benchopt.github.io/api.html.

Development
-----------

Dependencies are declared only in the ``requirements`` attribute of the objective, datasets, solvers and plots.
To run the test suite, install them with ``benchopt install`` (which needs an active conda environment):

.. code-block::

   $ conda create -n tsfm python=3.13 && conda activate tsfm
   $ pip install --group dev   # benchopt + pytest, requires pip >= 25.1
   $ benchopt install . -s Chronos2 -s Timestral -s TabICL-v2 -y
   $ python -m pytest

Type checking is configured in ``pyproject.toml``; run it with:

.. code-block::

   $ pip install pyright && pyright

Contributing
------------

The documentation, https://benchopt.github.io/tsradar/, explains how to
contribute and lists the datasets, models and metrics of the benchmark.

- `doc/adding_a_model.rst <doc/adding_a_model.rst>`_: add a model as a solver, and which adapter each task uses.
- `doc/adding_a_dataset.rst <doc/adding_a_dataset.rst>`_: add a dataset, and what it returns for each task.
- `AGENTS.md <AGENTS.md>`_: notes for coding agents, with the ``add-tsfm-model`` and ``add-tsradar-dataset`` skills in ``.agents/skills/``.

License
-------

The code in this repository is released under the `MIT License <LICENSE>`_.

Some datasets, models, and other third-party resources used or downloaded by this
repository may carry different licenses. Please refer to their respective terms and
ensure compliance with them separately.

.. |Build Status| image:: https://github.com/benchopt/benchmark_tsfm/workflows/Tests/badge.svg
   :target: https://github.com/benchopt/benchmark_tsfm/actions
.. |Python 3.12+| image:: https://img.shields.io/badge/python-3.12%2B-blue
   :target: https://www.python.org/downloads/release/python-312/
