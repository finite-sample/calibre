"""Compact, serializable summaries of calibration fits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from sklearn.exceptions import NotFittedError


@runtime_checkable
class Reportable(Protocol):
    """Common interface for fitted estimators and evaluation results."""

    def summary(self) -> str:
        """Return a human-readable diagnostic summary."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """Return a detached snapshot for programmatic use."""
        ...


@dataclass(frozen=True)
class SelectionReport:
    """Record how the winning settings were selected."""

    sampling: str
    max_cv_samples: int | None
    n_observations: int
    n_events: int | None
    requested_folds: int
    n_folds: int
    scoring: str
    best_score: float
    n_candidates: int
    n_failed: int
    random_state: int | None

    def __str__(self) -> str:
        """Show the winning tuning score."""
        return f"{self.n_folds} folds, best {self.scoring} {self.best_score:.6g}"

    def summary(self) -> str:
        """Describe the sample, folds and candidate failures."""
        return (
            f"{self} on {self.n_observations:,} rows ({self.sampling}). "
            f"{self.n_failed} of {self.n_candidates} candidates failed."
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a detached snapshot of the tuning decisions."""
        return asdict(self)


def _effective_size(weight: np.ndarray) -> float:
    """Normalize inside each group so squaring extreme weights stays safe."""
    if not weight.size:
        return 0.0
    relative = weight / weight.max()
    return float(relative.sum() ** 2 / np.sum(relative**2))


@dataclass(frozen=True, repr=False)
class FitReport:
    """Describe the observations, weights and tuning behind one fitted curve.

    Event counts refer to positive-weight rows with a binary target. They
    are absent for continuous targets. Effective sizes are Kish weight
    concentration summaries and do not account for clustering or strata.
    The selection score was used for tuning and can be optimistic.
    """

    method: str
    n_input: int
    n_observations: int
    n_events: int | None
    event_rate: float | None
    effective_sample_size: float
    event_effective_size: float | None
    nonevent_effective_size: float | None
    max_weight_share: float
    weighted: bool
    parameters: tuple[tuple[str, float | int | str], ...]
    selection: SelectionReport | None
    class_counts: tuple[int, ...] | None

    def __str__(self) -> str:
        """Show the sample and the most consequential fitting decisions."""
        rows = f"{self.n_observations:,} rows"
        if self.n_events is not None:
            unit = "event" if self.n_events == 1 else "events"
            rows += f", {self.n_events:,} {unit}"
        if self.class_counts is not None:
            rows += f", {len(self.class_counts)} classes"
        if self.n_input > self.n_observations:
            excluded = self.n_input - self.n_observations
            unit = "row" if excluded == 1 else "rows"
            rows += f", {excluded:,} zero-weight {unit} excluded"
        lines = [f"{self.method} fitted on {rows}."]
        if self.parameters:
            lines.append(
                ", ".join(
                    f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in self.parameters
                )
            )
        s = self.selection
        if s:
            text = f"Tuning used {s.n_observations:,} rows"
            if s.n_events is not None:
                text += f" with {s.n_events:,} events"
            text += f" across {s.n_folds} folds"
            if s.requested_folds != s.n_folds:
                text += f" ({s.requested_folds} requested)"
            lines.append(text + ".")
            if s.sampling == "rare_class":
                lines.append(
                    f"A proportional sample of {s.max_cv_samples:,} would have "
                    "too few minority cases for the requested folds."
                )
            elif s.sampling == "stratified":
                lines.append("Sampling preserved class proportions.")
            elif s.sampling == "random":
                lines.append("Tuning used a random subsample.")
            elif s.sampling == "small_remainder":
                lines.append("Stratification would leave fewer than two rows out.")
            if s.n_failed:
                lines.append(f"{s.n_failed} of {s.n_candidates} candidates failed.")
        if self.weighted:
            lines.append(
                f"Largest weight share {self.max_weight_share:.2%}. "
                f"Kish effective sample size {self.effective_sample_size:,.2f}."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Use the compact display in notebooks."""
        return str(self)

    def summary(self) -> str:
        """Show fit details, including tuning loss and weight concentration.

        Returns:
            str: A multiline summary of this fit.
        """
        lines = [str(self)]
        if self.class_counts is not None:
            lines.append("Class counts " + ", ".join(map(str, self.class_counts)) + ".")
            if 0 in self.class_counts:
                lines.append("Some classes have no observed examples.")
        if self.event_rate is not None:
            label = "Weighted event rate" if self.weighted else "Event rate"
            lines.append(f"{label} {100 * self.event_rate:.6g}%.")
            if self.n_events in (0, self.n_observations):
                lines.append("Only one outcome class has positive weight.")
        s = self.selection
        if s:
            if (
                s.n_events is not None
                and min(s.n_events, s.n_observations - s.n_events) == s.n_folds
            ):
                lines.append("Each validation fold has only one minority case.")
            lines.append(
                f"Best tuning {s.scoring.replace('_', ' ')} "
                f"{s.best_score:.6g} across {s.n_candidates} candidates. "
                "Evaluate on fresh data."
            )
        else:
            lines.append("No cross-validation was used to select settings.")
        if self.weighted and self.n_events is not None:
            lines.append(
                f"Kish effective sizes for events {self.event_effective_size:.2f}"
                f", non-events {self.nonevent_effective_size:.2f}."
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Export the report without storing observations or predictions.

        Returns:
            dict: JSON-compatible fields and named parameters.
        """
        result = asdict(self)
        result["parameters"] = dict(self.parameters)
        return result


class FitReportingMixin:
    """Share one fit lifecycle and display across binary and multiclass models."""

    fit_report_: FitReport

    def __str__(self) -> str:
        """Display the fitted sample or the estimator settings before fitting."""
        report = getattr(self, "fit_report_", None)
        return str(report) if report is not None else repr(self)

    def summary(self) -> str:
        """Summarize the fitted sample, weights and tuning decisions.

        Returns:
            str: Details from the most recent successful fit. Use
                ``fit_report_.to_dict()`` for machine-readable fields.
        """
        return self._require_report().summary()

    def to_dict(self) -> dict[str, Any]:
        """Return the fitted summary as a detached dictionary."""
        return self._require_report().to_dict()

    def _require_report(self) -> FitReport:
        """Guard reporting for estimators with and without scikit-learn tags."""
        if not hasattr(self, "fit_report_"):
            raise NotFittedError("Call fit() before requesting a report.")
        return self.fit_report_

    def _report_parameters(self) -> dict[str, float | int | str]:
        """Let subclasses declare their own fitted settings."""
        return {}

    def _make_fit_report(
        self,
        y: np.ndarray,
        weight: np.ndarray | None = None,
        selection: SelectionReport | None = None,
        *,
        n_classes: int | None = None,
    ) -> FitReport:
        """Snapshot the positive-weight sample and the actual tuning decisions."""
        w = np.ones(y.size) if weight is None else weight
        positive = w > 0
        w = w[positive]
        target = y[positive]
        binary = n_classes is None and bool(np.all((target == 0) | (target == 1)))
        counts = None
        if n_classes is not None:
            counts = tuple(np.bincount(target, minlength=n_classes).tolist())
        return FitReport(
            method=type(self).__name__,
            n_input=y.size,
            n_observations=w.size,
            n_events=int(np.count_nonzero(target)) if binary else None,
            event_rate=float(w[target == 1].sum() / w.sum()) if binary else None,
            effective_sample_size=_effective_size(w),
            event_effective_size=_effective_size(w[target == 1]) if binary else None,
            nonevent_effective_size=_effective_size(w[target == 0]) if binary else None,
            max_weight_share=float(w.max() / w.sum()),
            weighted=weight is not None,
            parameters=tuple(self._report_parameters().items()),
            selection=selection,
            class_counts=counts,
        )
