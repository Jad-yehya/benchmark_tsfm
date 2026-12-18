Solvers
=======

Generated from ``solvers/``: the first paragraph of each class docstring, its
parameters (description from the ``Parameters`` section of the docstring, and
grid of values) and its requirements.

Solvers are grouped by base class, with the solvers tagged EEG apart.
Foundation models derive from
:class:`~benchmark_utils.base_solver.BaseTSFMSolver` and implement capabilities
(``forecast_batch``, ``embed_batch``, ``time_embed_batch``), which the shared
adapters turn into every task. Tabular foundation models derive from
:class:`~benchmark_utils.tabular_fm.TabularFMSolver`. The other solvers build
their own adapters: baselines, task-specific models and API clients.
**Implements** lists the capabilities a solver defines, and ``build_adapter``
when it overrides the default adapters.

.. benchopt-components:: solvers
   :methods: forecast_batch, embed_batch, time_embed_batch, build_adapter

   Time series foundation models: base:BaseTSFMSolver
   EEG models: tag:EEG
   Tabular foundation models: base:TabularFMSolver
   Solvers with their own adapters: base:BaseSolver
