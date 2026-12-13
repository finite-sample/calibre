Fit and Plateau Diagnostics
===========================

Isotonic regression produces a step function, and each step is a *plateau*: a
range of input scores that all come out equal. Inside a plateau, cases are
indistinguishable — which matters as soon as you rank, threshold, or bucket the
output.

These functions find the plateaus and report how much data each one rests on.
The analysis is purely structural: it describes the shape of a fitted curve and
does not test whether a plateau is statistically justified.

Diagnostics
-----------

.. autofunction:: calibre.run_plateau_diagnostics

.. autofunction:: calibre.detect_plateaus

.. autofunction:: calibre.diagnostics.analyze_plateau_simple

Usage
-----

.. code-block:: python

   import numpy as np

   from calibre import IsotonicCalibrator, run_plateau_diagnostics

   rng = np.random.default_rng(0)
   scores = np.sort(rng.random(400))
   labels = (rng.random(400) < scores).astype(float)

   calibrator = IsotonicCalibrator().fit(scores, labels)
   report = run_plateau_diagnostics(scores, calibrator.transform(scores))

   print(f"{report['n_plateaus']} plateaus")
   for plateau in report["plateaus"][:3]:
       low, high = plateau["input_score_range"]
       print(
           f"  [{low:.3f}, {high:.3f}] -> {plateau['calibrated_value']:.3f} "
           f"({plateau['n_observations']} observations, {plateau['support']})"
       )

Plateaus flagged ``very_sparse`` rest on few observations.
``report["warnings"]`` collects those as readable messages.

Built-in diagnostics
--------------------

Every calibrator can run this automatically at fit time:

.. code-block:: python

   from calibre import IsotonicCalibrator

   cal = IsotonicCalibrator(enable_diagnostics=True)
   cal.fit(scores, labels)

   if cal.has_diagnostics():
       print(cal.diagnostic_summary())

Scope
-----

The plateau labels describe the number of observations on each flat region.
Earlier changelogs advertised
bootstrap tie stability, conditional AUC among tied pairs, minimum detectable
difference, and a supported/limited-data/inconclusive classifier. None of those
were ever written.

For a statistical rather than structural account of a fitted curve — where the
flat regions are, and how much of the score they cost you — use the CORP
decomposition in :doc:`evaluation`.

Reporting interface
-------------------

All six single-score calibrators and the multiclass temperature scaler
support the same three operations. Printing the fitted model shows the
sample and fitted settings. The summary explains the fit in more detail.
The dictionary preserves full precision and excludes individual observations.

.. code-block:: python

   from calibre import Reportable, TemperatureScaler

   model = TemperatureScaler().fit([[0.7, 0.2, 0.1], [0.3, 0.6, 0.1]], [0, 1])
   assert isinstance(model, Reportable)
   print(model)
   print(model.summary())
   assert model.to_dict()["class_counts"] == (1, 1, 0)

Calibration reports, reliability diagrams, policy comparisons, policy
selections and tuning reports implement the same interface. A decision
selection exports its validation results without case IDs. Keep the original
object to check for overlap with a test set. A dictionary is a snapshot,
so it cannot refit a model or reproduce those overlap checks.

.. autoclass:: calibre.Reportable
   :members: summary, to_dict

Fit reports
-----------

Print a fitted calibrator to see how many observations it used, which settings
it selected and how it sampled rows for tuning. Call ``summary()`` for the
event rate and tuning loss. The fitted object keeps its usual scikit-learn
interface, including ``transform()`` for new scores.

.. code-block:: python

   import numpy as np
   from calibre import SplineCalibrator

   scores = np.linspace(0, 1, 100)
   labels = (np.arange(100) * 17 % 100 < 3).astype(float)
   model = SplineCalibrator(n_knots=5, max_cv_samples=20).fit(scores, labels)
   print(model)
   print(model.summary())
   record = model.fit_report_.to_dict()
   assert record["selection"]["sampling"] == "rare_class"
   assert record["selection"]["n_folds"] == 3

Here a proportional sample of 20 would contain fewer than one event on
average. The search uses all 100 observations and reduces five folds to three.
Each validation fold contains one event. The winning loss helped select the
model and can be optimistic. Use :func:`calibre.calibration_report` to
evaluate predictions on independent observations.

With observation weights, the report gives the largest share of total weight
and Kish's effective sample size, the squared sum of weights divided by the
sum of their squares. For binary outcomes, the report repeats this calculation
within events and non-events. An empty group has effective size zero.
Continuous outcomes have no event counts or class-specific effective sizes.
These numbers describe concentration. They cannot account for survey strata,
clusters or the relationship between weights and outcomes.

.. autoclass:: calibre.FitReport
   :members: summary, to_dict

.. autoclass:: calibre.SelectionReport
