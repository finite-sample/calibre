"""Isotonic regression calibrator with optional plateau diagnostics.

This module provides isotonic regression calibration, which is a non-parametric
method that fits a monotonically increasing function to data. It can optionally
perform sophisticated plateau analysis to distinguish between genuine flat
regions and artifacts of limited data.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ..base import BaseCalibrator
from ..utils import check_array_1d, check_arrays, check_fitted

logger = logging.getLogger(__name__)


class IsotonicCalibrator(BaseCalibrator):
    """Isotonic regression calibrator.

    This calibrator wraps sklearn's IsotonicRegression for probability calibration.

    Args:
        y_min: Lower bound for the calibrated values.
        y_max: Upper bound for the calibrated values.
        increasing: Whether the calibration function should be increasing.
        out_of_bounds: How to handle out-of-bounds values in transform.
            Options: 'nan', 'clip', 'raise'.
        enable_diagnostics: Whether to enable plateau diagnostics analysis.

    Examples:
        >>> import numpy as np
        >>> from calibre import IsotonicCalibrator
        >>>
        >>> X = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        >>> y = np.array([0, 0, 1, 1, 1])
        >>>
        >>> # Basic usage
        >>> cal = IsotonicCalibrator()
        >>> _ = cal.fit(X, y)
        >>> X_calibrated = cal.transform(X)
        >>>
        >>> # With diagnostics
        >>> cal = IsotonicCalibrator(enable_diagnostics=True)
        >>> _ = cal.fit(X, y)
        >>> cal.has_diagnostics()
        True
        >>> cal.get_diagnostics()["n_plateaus"]
        2

    Notes:
        Isotonic regression finds the best monotonic fit to the data, which is
        particularly useful for calibration because well-calibrated predictions
        should maintain the rank order of predictions while improving probability
        estimates.

    See Also:
        NearlyIsotonicCalibrator : Relaxed monotonicity constraint
        SplineCalibrator : Smooth monotone spline calibration
    """

    isotonic_: IsotonicRegression

    def __init__(
        self,
        *,
        y_min: float | None = None,
        y_max: float | None = None,
        increasing: bool = True,
        out_of_bounds: str = "clip",
        enable_diagnostics: bool = False,
    ):
        # Call base class __init__ for diagnostic support
        super().__init__(enable_diagnostics=enable_diagnostics)

        self.y_min = y_min
        self.y_max = y_max
        self.increasing = increasing
        self.out_of_bounds = out_of_bounds

    def _fit_impl(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        """Implement the isotonic regression fitting logic.

        Args:
            X: The training input samples (predicted probabilities).
            y: The target values (true labels).
            sample_weight: Per-observation weights, passed straight through to
                scikit-learn's ``IsotonicRegression.fit``.

        Notes:
            This method implements the actual fitting logic. Data storage,
            diagnostics, and return value are handled by the base class fit() method.
        """
        X, y = check_arrays(X, y)

        # Fit standard isotonic regression
        self.isotonic_ = IsotonicRegression(
            y_min=self.y_min,
            y_max=self.y_max,
            increasing=self.increasing,
            out_of_bounds=self.out_of_bounds,
        )
        self.isotonic_.fit(X, y, sample_weight=sample_weight)

    def _report_parameters(self) -> dict[str, float | int | str]:
        """Return fitted settings for the shared report."""
        return {
            "increasing": bool(self.isotonic_.increasing_),
            "out_of_bounds": self.out_of_bounds,
        }

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply isotonic calibration to new data.

        Args:
            X: The values to be calibrated.

        Returns:
            Calibrated values.

        """
        check_fitted(self, ["isotonic_"])
        isotonic = self.isotonic_
        return np.asarray(isotonic.transform(check_array_1d(X)))
