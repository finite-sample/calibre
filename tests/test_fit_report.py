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


def test_tuning_report_with_random_state_object():
    x = np.linspace(0, 1, 20)
    y = np.arange(20) % 2
    seeded = SplineCalibrator(random_state=0).fit(x, y)
    rng = np.random.RandomState(0)
    fitted = SplineCalibrator(random_state=rng).fit(x, y)
    np.testing.assert_allclose(fitted.transform(x), seeded.transform(x))
    assert fitted.fit_report_.selection.random_state is None
    assert seeded.fit_report_.selection.random_state == 0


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


def test_every_public_estimator_implements_the_report_contract():
    import calibre

    x = np.linspace(0.01, 0.99, 80)
    y = (np.arange(x.size) % 3 == 1).astype(int)
    models = {
        "IsotonicCalibrator": ("increasing", {}),
        "CenteredIsotonicCalibrator": ("centers", {}),
        "RelaxedPAVACalibrator": ("min_increment", {"min_increment": 0.0}),
        "NearlyIsotonicCalibrator": ("lam", {"lam": 0.1}),
        "CDIIsotonicCalibrator": ("thresholds", {"thresholds": [0.5]}),
        "SplineCalibrator": ("alpha", {"alpha": 0.01, "n_knots": 5}),
        "TemperatureScaler": ("temperature", {}),
    }
    exported = {
        name for name in calibre.__all__ if hasattr(getattr(calibre, name), "fit")
    }
    assert exported == set(models) | {"BaseCalibrator"}
    for name, (setting, options) in models.items():
        model = getattr(calibre, name)(**options)
        scores = np.column_stack([1 - x, x]) if name == "TemperatureScaler" else x
        assert model.fit(scores, y) is model
        assert isinstance(model, calibre.Reportable)
        assert isinstance(model.fit_report_, calibre.Reportable)
        assert setting in model.to_dict()["parameters"]
        assert model.summary() == model.fit_report_.summary()
        assert str(model) == str(model.fit_report_)
        assert json.dumps(model.to_dict(), allow_nan=False)
        assert model.transform(scores).shape == scores.shape


def test_multiclass_fit_reports_missing_classes_and_clears_failed_refits():
    from calibre import TemperatureScaler

    scores = np.array([[0.7, 0.1, 0.2], [0.2, 0.7, 0.1]])
    model = TemperatureScaler().fit(scores, np.array([0, 1]))
    assert model.fit_report_.class_counts == (1, 1, 0)
    assert model.fit_report_.n_events is None
    assert "no observed examples" in model.summary()
    with pytest.raises(ValueError, match="labels must lie"):
        model.fit(scores, np.array([0, 3]))
    assert not hasattr(model, "fit_report_")
    assert not hasattr(model, "temperature_")


def test_evaluation_results_report_without_leaking_validation_ids():
    import calibre

    x = np.linspace(0.01, 0.99, 80)
    y = (np.arange(x.size) % 3 == 1).astype(int)
    decision = calibre.select_decision_policy(
        y,
        {"raw": x},
        task=calibre.DecisionTask(cost=0.5),
        policies={
            "threshold": calibre.DecisionPolicy(prediction="raw"),
            "never": calibre.DecisionPolicy(rule="none"),
        },
        reference="never",
        case_ids=[f"private-{i}" for i in range(x.size)],
    )
    for obj in (
        decision,
        decision.validation,
        calibre.corp_reliability(y, x),
        calibre.calibration_report(y, x),
    ):
        assert isinstance(obj, calibre.Reportable)
        assert obj.summary()
        assert "private-" not in json.dumps(obj.to_dict(), allow_nan=False)
        assert "private-" not in str(obj)


@pytest.mark.parametrize("link", ["logit", "identity"])
def test_fixed_design_weight_identities_and_report_denominators(link):
    """A fixed design preserves the fit when the same mass is represented twice."""
    rng = np.random.default_rng(15)
    x = rng.random(150)
    y = rng.binomial(1, x)
    weights = rng.integers(1, 6, size=x.size).astype(float)
    grid = np.linspace(0, 1, 101)

    def fit(scores, targets, mass):
        model = SplineCalibrator(link=link, knots="uniform", n_knots=5, alpha=1e-3)
        return model.fit(scores, targets, sample_weight=mass)

    model = fit(x, y, weights)
    order = rng.permutation(x.size)
    permuted = fit(x[order], y[order], weights[order])
    assert permuted.to_dict() == model.to_dict()
    split = fit(np.repeat(x, 2), np.repeat(y, 2), np.repeat(weights / 2, 2))
    assert split.fit_report_.n_observations == 2 * model.fit_report_.n_observations
    assert split.fit_report_.event_rate == model.fit_report_.event_rate
    for other in (permuted, split, fit(x, y, 10 * weights)):
        np.testing.assert_allclose(
            model.transform(grid), other.transform(grid), atol=1e-9, rtol=0
        )
    plain = fit(x, y, None)
    unit = fit(x, y, np.ones_like(x))
    np.testing.assert_allclose(plain.transform(grid), unit.transform(grid), atol=1e-9)
    twice = fit(x, y, np.r_[2.0, np.ones(x.size - 1)])
    duplicate = fit(np.append(x, x[0]), np.append(y, y[0]), None)
    np.testing.assert_allclose(
        twice.transform(grid), duplicate.transform(grid), atol=1e-9, rtol=0
    )
