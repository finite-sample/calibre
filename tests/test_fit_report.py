"""The report follows the actual fit, including failures and zero weights."""

import json

import numpy as np
import pytest
from sklearn.base import clone

from calibre import (
    IsotonicCalibrator,
    NearlyIsotonicCalibrator,
    SplineCalibrator,
    select_by_cv,
)


def test_weight_concentration_is_scale_invariant_and_serializable():
    x = np.linspace(0, 1, 5)
    weights = np.array([1, 3, 2, 2, 0], dtype=float)
    y = np.array([1, 1, 0, 0, 1])
    for scale in [1.0, 1e200, 1e-200]:
        m = IsotonicCalibrator()
        assert m.fit(x, y, sample_weight=weights * scale) is m
        r = m.fit_report_
        assert (r.n_input, r.n_observations, r.n_events) == (5, 4, 2)
        assert r.event_rate == pytest.approx(0.5)
        assert r.effective_sample_size == pytest.approx(64 / 18)
        assert r.event_effective_size == pytest.approx(16 / 10)
        assert r.nonevent_effective_size == pytest.approx(2)
        assert r.max_weight_share == pytest.approx(3 / 8)
        assert r.selection is None
        assert "37.50%" in m.summary()
        assert json.loads(json.dumps(r.to_dict(), allow_nan=False))["n_events"] == 2
        assert not hasattr(clone(m), "fit_report_")


@pytest.mark.parametrize(
    ("events", "sampling", "size", "used", "folds"),
    [(3, "rare_class", 100, 3, 3), (30, "stratified", 20, 6, 5)],
)
def test_summary_explains_tuning(events, sampling, size, used, folds):
    x = np.linspace(0, 1, 100)
    y = (np.arange(100) * 17 % 100 < events).astype(float)
    m = SplineCalibrator(n_knots=5, max_cv_samples=20).fit(x, y)
    r = m.fit_report_
    assert str(m) == str(r)
    assert r.selection.sampling == sampling
    assert r.selection.n_observations == size
    assert r.selection.n_events == used
    assert r.selection.n_folds == folds
    assert r.selection.requested_folds == 5
    assert r.to_dict()["parameters"]["alpha"] == m.alpha_
    assert r.n_observations == 100
    if events == 3:
        assert "one minority case" in m.summary()
        assert "proportional sample" in str(r)
    else:
        assert "preserved class proportions" in str(r)
    before = r.to_dict()
    y[:] = 0
    assert r.to_dict() == before
    with pytest.raises(ValueError, match="finite total"):
        m.fit(x, y, sample_weight=np.full(100, 1e308))
    assert not hasattr(m, "fit_report_")


def test_nearly_isotonic_refit_and_continuous_targets():
    x = np.linspace(0, 1, 50)
    m = NearlyIsotonicCalibrator(lam="auto").fit(x, x)
    assert m.fit_report_.n_events is None
    assert m.fit_report_.selection.n_events is None
    assert m.fit_report_.selection.n_candidates == m.N_AUTO_LAMBDAS
    m.set_params(lam=0.5).fit(x, np.zeros_like(x))
    assert m.fit_report_.selection is None
    assert m.fit_report_.event_effective_size == 0
    assert "Only one outcome" in m.summary()


def test_failed_candidates_counted_without_changing_selected_dict():
    reports = []
    x = np.linspace(0, 1, 50)
    params = select_by_cv(
        IsotonicCalibrator,
        {"out_of_bounds": ["invalid", "clip"]},
        x,
        np.arange(50) % 2,
        on_selection=reports.append,
    )
    assert params == {"out_of_bounds": "clip"}
    assert len(reports) == 1
    assert reports[0].n_failed == 1
    assert reports[0].sampling == "full"
