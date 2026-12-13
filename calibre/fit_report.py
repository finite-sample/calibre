"""Compact, serializable summaries of calibration fits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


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

    def __str__(self) -> str:
        """Show the sample and the most consequential fitting decisions."""
        rows = f"{self.n_observations:,} rows"
        if self.n_events is not None:
            unit = "event" if self.n_events == 1 else "events"
            rows += f", {self.n_events:,} {unit}"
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


def _fit_report(
    model: Any,
    y: np.ndarray,
    weight: np.ndarray | None,
    selection: SelectionReport | None,
) -> FitReport:
    """Snapshot the fit before the caller can mutate the input arrays."""
    w = np.ones(y.size) if weight is None else weight
    positive = w > 0
    w = w[positive]
    target = y[positive]
    binary = bool(np.all((target == 0) | (target == 1)))
    settings = []
    for name in ("n_knots", "alpha", "lam", "min_increment", "bandwidth"):
        if hasattr(model, name + "_"):
            value = getattr(model, name + "_")
            settings.append(
                (name, value.item() if isinstance(value, np.generic) else value)
            )
    if hasattr(model, "link"):
        settings.append(("link", model.link))
    return FitReport(
        method=type(model).__name__,
        n_input=y.size,
        n_observations=w.size,
        n_events=int(np.count_nonzero(target)) if binary else None,
        event_rate=float(w[target == 1].sum() / w.sum()) if binary else None,
        effective_sample_size=_effective_size(w),
        event_effective_size=_effective_size(w[target == 1]) if binary else None,
        nonevent_effective_size=_effective_size(w[target == 0]) if binary else None,
        max_weight_share=float(w.max() / w.sum()),
        weighted=weight is not None,
        parameters=tuple(settings),
        selection=selection,
    )
