Metrics
=======

The task of a dataset sets the metrics it is scored with. A dataset can report
more of them with the ``extra_metrics`` key of ``get_data``. All metrics are
lower is better, except those flagged below.

.. _adding-a-metric:

Adding a metric
---------------

For classification, anomaly detection and event detection, write the function
in ``benchmark_utils/metrics.py`` and add it to the dict of the task
(``CLASSIFICATION_METRICS``, ``AD_METRICS`` or ``EVENT_METRICS``). Every dataset
of the task then reports it. Add its name to ``HIGHER_IS_BETTER`` if higher is
better, and add a test. For forecasting, see
`Adding a forecasting metric or a protocol`_.

.. _forecasting-metrics:

Forecasting
-----------

Every forecasting dataset reports the three tsradar metrics ``sql``, ``mase``
and ``wql``, computed the same way on every dataset. ``sql`` ranks the
leaderboard. GIFT-Eval, fev-bench and TIME
also report parity metrics named ``<protocol>_<metric>``, which reproduce how
each benchmark scores its own leaderboard. The engine and the tsradar metrics
are in ``benchmark_utils/forecasting_metrics.py``. Each parity protocol is
defined in its dataset file.

Default metrics
~~~~~~~~~~~~~~~

A row is one (series, window) pair and a cell is one (row, variate). For a
cell, :math:`y_t` is the target at the valid steps :math:`t` of the horizon,
:math:`\hat y^q_t` the forecast at level :math:`q` and :math:`s` the scale.

``sql``, scaled quantile loss (primary, probabilistic)
   :math:`\frac{1}{9}\sum_q \operatorname{mean}_t \mathrm{QL}_q(t) / s`.
``mase``, mean absolute scaled error (point)
   :math:`\operatorname{mean}_t |y_t - \hat y^{0.5}_t| / s`.
``wql``, weighted quantile loss (secondary)
   :math:`\frac{1}{9}\sum_q \sum_t \mathrm{QL}_q(t) / \sum_t |y_t|`.

The quantile loss is :math:`\mathrm{QL}_q = 2\,|(y - \hat y^q)(\mathbb
1\{\hat y^q \ge y\} - q)|`, twice the pinball loss. The scale :math:`s` is the
in-sample error of the seasonal naive forecast on the window's own history
``x[:cutoff]``: :math:`\operatorname{mean}_t |x_t - x_{t-m}|`, with the lag
:math:`m` of `Seasonality`_. A score of 1 means as good as that in-sample
forecast. It is not the ``SeasonalNaive`` solver, which may use another lag.

Averaging
~~~~~~~~~

Each cell gives one value. The cells of a series (its windows and variates)
are averaged, then the series are averaged. So every series weighs the same,
whatever its length or number of windows. Both means skip NaN cells, and a
series with only NaN cells drops out. Comparing across datasets (ratio to
Seasonal Naive, geometric mean) is left to the plots.

``wql`` divides by the cell's own :math:`\sum_t |y_t|`. A cell whose targets
are all zero is NaN and drops out, and cells close to zero are noisy. This is
why ``wql`` is a secondary metric, and why ``sql`` and ``mase``, which divide
by a per-series scale, rank the leaderboard.

Common conventions
~~~~~~~~~~~~~~~~~~

These rules hold for the tsradar metrics and for every parity protocol, unless
a knob below says otherwise.

- The point forecast is the 0.5 quantile.
- Quantile metrics use the nine levels 0.1, ..., 0.9, picked from the
  forecast's levels within 1e-6. A superset works. A median-only forecast is
  scored as nine equal quantiles, so its ``sql`` equals its ``mase``. Any
  other missing level raises.
- Missing (NaN or inf) or imputed (``nan_mask``) targets never count. They
  are also skipped in the history used for the scale.
- A zero or undefined scale drops the values it scales. A ratio whose
  denominator is zero is NaN.
- A forecast with a NaN or inf value gives NaN and a warning. A model that leaks the future gets inf on
  every metric.
- Everything is computed in float64.

Seasonality
~~~~~~~~~~~

The tsradar lag is ``gluonts_seasonality(freq)``, the rule of gluonts 0.15.1
``get_seasonality``. The table gives the lag of one step of the base unit. A
multiple divides it, and the lag is 1 if the division is not exact (``15min``
gives 96, ``6h`` gives 4).

====== ==== ==== == = = == = = =====
Unit   s    min  h  D W M  B Q other
Lag    3600 1440 24 1 1 12 5 4 1
====== ==== ==== == = = == = = =====

When the history is not longer than the lag, the tsradar scale falls back to
lag 1, as gluonts does. The dataset's ``meta["seasonality"]`` keeps feeding
the parity protocols and the ``SeasonalNaive`` baseline, except on fev-bench
where the baseline reads ``baseline_seasonality``.

============ ========================== ========================================
Dataset      tsradar lag                ``meta["seasonality"]``
============ ========================== ========================================
Monash       gluonts rule               ``from_aeon`` table (``D`` 7, ``W`` 52)
Enedis       gluonts rule (``D`` 1)     one day, one week for ``D``
GIFT-Eval    gluonts rule               gluonts rule
fev-bench    gluonts rule               the task's ``seasonality``
TIME         gluonts rule               gluonts rule
============ ========================== ========================================

Parity protocols
~~~~~~~~~~~~~~~~

Each benchmark is reproduced by one ``Protocol``, the ``PROTOCOL`` of its
dataset file. The dataset returns ``protocol_metrics(PROTOCOL)`` as
``extra_metrics``, so the parity metrics come after the tsradar ones, and only
on their own benchmark.

========= =========== ============================================== ===================
Protocol  Benchmark   Upstream code                                  Metrics
========= =========== ============================================== ===================
gluonts   GIFT-Eval   gluonts 0.15.1 ``evaluate_model(axis=None,     mase, crps, mae,
                      mask_invalid_label=True,                       mse, rmse, nd,
                      allow_nan_forecast=False)``                    smape, mape
fev       fev-bench   github.com/autogluon/fev at ``edcc51ad``,      sql, mase, wql,
                      with ``epsilon: 1.0`` on WAPE and WQL          wape
time      TIME        github.com/zqiao11/TIME at ``6d3ba115``,       mase, crps, mae,
                      ``compute_per_window_metrics_from_quantiles``  mse, rmse, nd,
                      and ``compute_local_leaderboard.py``           smape, mape
========= =========== ============================================== ===================

Each metric is reported as ``<protocol>_<metric>``, e.g. ``fev_sql``.

The full commits are ``edcc51ad3c1f5db6148c31a5721788afdfb703dc`` for fev
and ``6d3ba1150dfe8e551bc280cba2971bdb276f4f6b`` for TIME. ``crps`` is the
``wql`` formula and ``wape`` is ``nd``
(:math:`\sum|e| / \sum|y|`). ``mape`` and ``smape`` skip the steps where they
are not finite, as gluonts and TIME do.

The protocols differ only by the knobs below.

====================  ========  ========  =========  =========
Knob                  tsradar   gluonts   fev        time
====================  ========  ========  =========  =========
``unit``              series    all       window     cell
``history_nan``       pairwise  pairwise  pairwise   collapse
``short_history``     lag1      lag1      undefined  undefined
``ratio_eps``         None      None      1.0        None
====================  ========  ========  =========  =========

``unit``
   What one value is computed over before averaging. ``all`` pools every
   (row, variate, step). ``window`` gives one value per (window, variate),
   then takes the mean over variates and windows, NaN propagating. ``cell``
   gives one value per (row, variate), then the NaN-skipping mean over cells.
   ``series`` is described in `Averaging`_.
``history_nan``
   ``pairwise`` skips the lag pairs with a missing end, so the lag never spans
   a gap. ``collapse`` removes missing values first, so the lag spans gaps.
``short_history``
   ``lag1`` falls back to lag 1 when the history is not longer than the lag.
   ``undefined`` leaves the scale undefined.
``ratio_eps``
   ``None`` divides sums for ``nd`` and ``wql``. A float divides means and
   floors the denominator at this value, as fev does.

fev windows are global cutoffs shared by all series and scored one at a time.
The objective passes ``row_index``, which gives each row its series and its
window position counted from the series end. Rows with the same position form
one fev window, which matches fev whenever the series end together.

Parity evidence
~~~~~~~~~~~~~~~

- ``gluonts_*``, ``fev_*`` and ``time_*`` match values stored from the
  upstream scorers on two synthetic tasks with every NaN and degenerate case,
  at rtol 1e-10 (``tests/benchmark_utils/test_protocol_metrics.py``).
- On the released Real-TSF/TIME-Output predictions, our windows, targets and
  histories give the stored per-cell metrics within the float16 error of
  ``predictions.npz``. The MASE scale matches to 1e-15.

Known deviations
~~~~~~~~~~~~~~~~

- gluonts and fev raise on a NaN forecast, and TIME drops the cells it makes
  NaN. We report NaN and warn. gluonts also accepts inf forecasts, which we
  treat as invalid.
- Inf labels and inf history values count as missing for every protocol.
  fev and TIME only treat NaN as missing.
- A gluonts ratio metric (``nd``, ``crps``) whose labels are all zero gives
  NaN. gluonts gives inf.
- gluonts computes in the input dtype, often float32. Our float64 values can
  differ at the float32 rounding level (about 1e-7 relative).
- TIME's leaderboard divides each task by its ``seasonal_naive`` value and
  takes a geometric mean. That step is not done here. Upstream's baseline
  samples statsforecast intervals at random, so normalize by the published
  TIME-Output values rather than by our ``SeasonalNaive``.

Adding a forecasting metric or a protocol
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A core metric is one ``_Metric`` entry in ``_METRICS``. List it in
``TSRADAR`` to report it on every forecasting dataset, or in the parity
protocol of a benchmark that scores it. Add its name to
``HIGHER_IS_BETTER`` if higher is better, and add a test. A new benchmark is
one ``PROTOCOL`` in its dataset file, with every knob set explicitly, one
column of the knob table and a parity test against the upstream scorer. The
``Protocol`` defaults are the tsradar settings.

Classification
--------------

.. benchopt-registry:: benchmark_utils.metrics.CLASSIFICATION_METRICS
   :flag: benchmark_utils.metrics.HIGHER_IS_BETTER
   :flag-label: higher is better

Anomaly detection
-----------------

.. benchopt-registry:: benchmark_utils.metrics.AD_METRICS
   :flag: benchmark_utils.metrics.HIGHER_IS_BETTER
   :flag-label: higher is better

Event detection
---------------

.. benchopt-registry:: benchmark_utils.metrics.EVENT_METRICS
   :flag: benchmark_utils.metrics.HIGHER_IS_BETTER
   :flag-label: higher is better
