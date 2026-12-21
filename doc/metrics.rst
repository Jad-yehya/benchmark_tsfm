Metrics
=======

Generated from ``benchmark_utils/metrics.py``. A dataset lists the metrics it
is scored with in the ``metrics`` key of ``get_data``.

Forecasting
-----------

.. benchopt-registry:: benchmark_utils.metrics.FORECASTING_METRICS
   :flag: benchmark_utils.metrics.HIGHER_IS_BETTER
   :flag-label: higher is better

Benchmark protocols
~~~~~~~~~~~~~~~~~~~

The ``gluonts_*`` (GIFT-Eval, BOOM), ``fev_*`` (fev-bench) and ``time_*``
(TIME) metrics score forecasts as each benchmark does. How the protocols
differ is described in :mod:`benchmark_utils.forecasting_metrics`.

.. benchopt-registry:: benchmark_utils.metrics.PROTOCOL_METRICS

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
