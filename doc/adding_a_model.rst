Adding a model
==============

A model is a solver file in ``solvers/`` that subclasses ``BaseTSFMSolver``
from ``benchmark_utils/base_solver.py``. The base class handles the device and
dtype, loads the model outside the timed part, and evaluates every task through
an adapter. Most models only call their network on a batch of series, and the
base class does the rest.


What a subclass implements
--------------------------

- ``supported_tasks``: the set of tasks the model can run. The solver is
  skipped on the other ones.
- ``model_id``: a string identifying the model variant. The model is reloaded
  only when it changes.
- ``load_model(device, dtype)``: returns the loaded model. It is called in
  ``set_objective``, so it is not timed.
- At least one of the three capabilities below.
- A ``Parameters`` section in the class docstring that describes every entry
  of ``parameters``. :doc:`solvers` shows it, and the doc build warns on a
  missing one.
- ``quantile_levels``, if the model forecasts: the levels of the quantiles
  that ``forecast_batch`` returns. Make it a ``functools.cached_property``
  when reading it needs the loaded model.

``inference_batch_size`` (128 by default) is the number of windows sent to the
model per call. Declare it as a parameter to lower it for a large model that
runs out of GPU memory.

==================== ====================== ===============================
Capability           Input, one per series  Output, one per series
==================== ====================== ===============================
``forecast_batch``   history ``(T, C)``     quantiles ``(H, C, Q)``
``embed_batch``      series ``(T, C)``      embedding ``(D,)``
``time_embed_batch`` series ``(T, C)``      embeddings ``(T', D)``
==================== ====================== ===============================

``forecast_batch`` also receives the covariates of each window and the
prediction length ``H``. ``T'`` is set by the model, e.g. by its patch size.

Implement every capability the model genuinely has, and none it would have to
fake. Handle the model's own constraints (context length, channels, NaN)
inside these methods, not in the adapters. ``supported_tasks`` lists only the
tasks that the capabilities can serve (see the table below); if a fallback
gives meaningless results for a model, leave that task out rather than
special-casing it.

Start from the closest existing solver:

=========================================== ========================================
Model                                       Example
=========================================== ========================================
embeddings only                             ``mantis.py``
forecasts only                              ``tirex2.py``
forecasts and per-step embeddings           ``chronos2.py``, ``timesfm.py``
forecasts and series embeddings             ``chronos.py``
in-context learning on the training labels  ``tabicl.py``, ``tabpfn.py``
                                            (see ``doc/tabular_fm.rst``)
=========================================== ========================================


Skipping a dataset
------------------

``skip()`` runs before the data is loaded. A solver reads what it needs from
``self.dataset_``: its ``task`` attribute, and its ``meta`` dict when the
dataset defines one. ``meta`` holds attributes that a dataset knows from its
parameters alone, such as ``n_classes`` and ``multivariate`` for UCR. A dataset
leaves out the keys it does not know, so read them with ``.get``. For example,
TabPFN-v2 skips datasets with more than 10 classes:

.. code-block:: python

    def skip(self):
        n_classes = getattr(self.dataset_, "meta", {}).get("n_classes", 0)
        if self.dataset_.task == "classification" and n_classes > 10:
            return f"{self.name} supports at most 10 classes"
        return super().skip()


Adapter API
-----------

The objective never calls the solver directly. ``run()`` calls
``build_adapter(task, model)`` and stores the result. ``get_result()`` returns
it as ``{"model": adapter}``, and the objective calls ``adapter.predict(...)``
to evaluate it.

The default ``build_adapter`` picks a strategy from the capabilities that the
subclass overrides. It detects them with ``can_forecast``, ``can_embed`` and
``can_time_embed``. For each task, the first capability available is used:

====================== ==================== ===================================
Task                   Capability           Strategy
====================== ==================== ===================================
forecasting            ``forecast_batch``   zero-shot forecast
forecasting            ``embed_batch``      ridge regression from the embedding
                                            of the last window to the horizon
classification         ``embed_batch``      linear probe on the embedding
classification         ``time_embed_batch`` linear probe on the mean-pooled
                                            temporal embedding
anomaly_detection      ``forecast_batch``   forecast error
anomaly_detection      ``embed_batch``      distance to the mean embedding
event_detection        ``time_embed_batch`` logistic regression per position
event_detection        ``embed_batch``      logistic regression on causal
                                            windows
====================== ==================== ===================================

The first row of each task is the preferred route, and the order of the
table is the order of the fallbacks. Forecasting and anomaly detection use the
model's own forecasts when it has a forecasting head; classification probes the
embedding of the whole series; event detection needs one embedding per time
step to locate events. A fallback lets a model take part in a task it was not
designed for, which is part of what the benchmark measures.

So most models never deal with adapters. They implement one of the three
capabilities, and the matching adapter is built for each task.

Override ``build_adapter`` only when the model is itself the predictor and
needs no adapter. For example, a tabular foundation model classifies by
in-context learning on the training labels, so its classification fits the
model directly instead of a linear probe on embeddings.


Testing
-------

.. code-block::

   $ benchopt install . -s <Name> -y
   $ benchopt test . --skip-install
   $ benchopt run . -s <Name> -d "Monash[debug=True]" -n 1

Run one ``debug`` dataset per supported task. For a forecaster, check that the
``leakage`` column is 0. A model that reads past ``x[:cutoff]`` is
disqualified (``leakage = 1``, every metric ``+inf``); the usual culprits are
padding, normalisation or a context window computed on the full series.

Add tests in ``tests/solvers/`` only for logic of your own (input preparation,
a custom ``skip``), not for the model's outputs. In the PR, list the tasks the
model runs on and anything unusual: licence, gated weights, API key, GPU
memory.
