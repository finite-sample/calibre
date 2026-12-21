"""Tests for the monotone spline machinery and the calibrators built on it.

The central claim under test is monotonicity. `SplineCalibrator` advertised it for
several releases while a B-spline basis with non-negative coefficients cannot
deliver it, and nothing in the suite ever checked -- so every assertion here that
mentions monotonicity is a regression test for that gap.
"""

from __future__ import annotations

import numpy as np
import pytest

# Configurations swept by the monotonicity tests. Small and large knot counts,
# every supported degree, and both knot-placement strategies.
BASIS_CONFIGS = [
    (5, 1, "uniform"),
    (5, 3, "quantile"),
    (10, 2, "uniform"),
    (10, 3, "quantile"),
    (20, 3, "quantile"),
]

LINKS = ["logit", "identity"]

# Every exported calibrator.
ALL_CALIBRATORS = [
    "CDIIsotonicCalibrator",
    "CenteredIsotonicCalibrator",
    "IsotonicCalibrator",
    "NearlyIsotonicCalibrator",
    "SplineCalibrator",
    "RelaxedPAVACalibrator",
]

# Nearly-isotonic penalizes monotonicity violations, while CDI-ISO permits bounded
# decreases away from operating thresholds. A violation in either estimator can
# therefore be the documented constraint working rather than a regression.
MONOTONE_CALIBRATORS = [
    c
    for c in ALL_CALIBRATORS
    if c not in {"CDIIsotonicCalibrator", "NearlyIsotonicCalibrator"}
]


def _make_calibrator(cls_name, **kwargs):
    """Construct a public calibrator, supplying required domain parameters."""
    import calibre

    cls = getattr(calibre, cls_name)
    if cls_name == "CDIIsotonicCalibrator":
        kwargs.setdefault("thresholds", [0.5])
    if cls_name == "RelaxedPAVACalibrator":
        kwargs.setdefault("min_increment", 0.0)
    return cls(**kwargs)


def _dataset(seed: int, n: int = 500, shape: str = "logistic"):
    """Generate a miscalibrated score/label pair.

    Parameters
    ----------
    seed
        Random seed.
    n
        Number of observations.
    shape
        Which true calibration curve to use.

    Returns
    -------
    x : ndarray
        Uncalibrated scores.
    y : ndarray
        Binary labels.
    """
    rng = np.random.default_rng(seed)
    if shape == "logistic":
        z = rng.normal(0, 2, n)
        p = 1.0 / (1.0 + np.exp(-z))
        x = 1.0 / (1.0 + np.exp(-1.8 * z))  # overconfident
    elif shape == "step":
        x = rng.random(n)
        p = np.where(x < 0.5, 0.1, 0.9)
    elif shape == "flat":
        x = rng.random(n)
        p = np.full(n, 0.3)
    else:  # concave
        x = rng.random(n)
        p = np.sqrt(x)
    y = (rng.random(n) < p).astype(float)
    return x, y


# --------------------------------------------------------------------------- #
# The basis itself
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("n_knots", "degree", "knots"), BASIS_CONFIGS)
def test_ispline_basis_columns_are_monotone(n_knots, degree, knots):
    """Every I-spline basis column must be non-decreasing.

    This is the property that makes non-negative coefficients sufficient for a
    monotone fit. A raw B-spline basis fails it -- its columns are bumps.
    """
    from calibre._core import monotone_spline_basis

    basis = monotone_spline_basis(n_knots=n_knots, degree=degree, knots=knots)
    x = np.linspace(0.0, 1.0, 600)
    basis.fit(x)
    M = basis.design(x)

    diffs = np.diff(M, axis=0)
    assert np.all(diffs >= -1e-10), f"minimum basis increment {diffs.min():.3e}"


@pytest.mark.parametrize(("n_knots", "degree", "knots"), BASIS_CONFIGS)
def test_ispline_basis_is_monotone_outside_the_knot_range(n_knots, degree, knots):
    """Monotonicity must also hold where the basis is extrapolated."""
    from calibre._core import monotone_spline_basis

    basis = monotone_spline_basis(n_knots=n_knots, degree=degree, knots=knots)
    basis.fit(np.linspace(0.2, 0.8, 400))
    M = basis.design(np.linspace(-0.5, 1.5, 800))

    diffs = np.diff(M, axis=0)
    assert np.all(diffs >= -1e-10), f"minimum extrapolated step {diffs.min():.3e}"


def test_ispline_basis_drops_the_constant_column():
    """The constant column is replaced by an explicit intercept.

    The full I-spline basis has ``I_0 = sum_j B_j = 1`` by partition of unity.
    Keeping it alongside an intercept would be exactly collinear.
    """
    from calibre._core import monotone_spline_basis

    basis = monotone_spline_basis(n_knots=8, degree=3, knots="uniform")
    x = np.linspace(0.0, 1.0, 300)
    basis.fit(x)
    M = basis.design(x)

    for j in range(M.shape[1]):
        assert not np.allclose(M[:, j], M[0, j]), f"unexpected constant column {j}"


# --------------------------------------------------------------------------- #
# Monotonicity of the fitted calibrators -- the regression test for A1
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize(("n_knots", "degree", "knots"), BASIS_CONFIGS)
def test_spline_calibrator_is_monotone(link, n_knots, degree, knots):
    """The fitted calibration curve must have exactly zero violations.

    Not "few" violations, not "within tolerance" -- monotonicity here is
    structural (non-negative coefficients on a monotone basis), so any violation
    beyond floating-point noise means the construction is wrong.
    """
    from calibre import SplineCalibrator

    x, y = _dataset(0, n=600)
    cal = SplineCalibrator(
        n_knots=n_knots, degree=degree, knots=knots, link=link, alpha=0.1
    )
    cal.fit(x, y)

    grid = np.linspace(x.min(), x.max(), 2000)
    fitted = cal.transform(grid)
    violations = int(np.sum(np.diff(fitted) < -1e-10))
    assert violations == 0, f"{violations} monotonicity violations"


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("seed", range(12))
def test_spline_calibrator_is_monotone_across_datasets(link, seed):
    """Zero violations across many random datasets and shapes."""
    from calibre import SplineCalibrator

    shape = ["logistic", "step", "flat", "concave"][seed % 4]
    x, y = _dataset(seed, n=400, shape=shape)
    cal = SplineCalibrator(link=link, alpha=0.1).fit(x, y)

    grid = np.linspace(-0.2, 1.2, 1500)
    fitted = cal.transform(grid)
    assert np.all(np.diff(fitted) >= -1e-10), f"seed={seed} shape={shape}: not monotone"


@pytest.mark.parametrize("alpha", [0.0, 1e-6, 0.01, 1.0, 100.0])
def test_pinned_spline_is_monotone(alpha):
    """The pinned spline shares the basis, so it inherits the guarantee."""
    from calibre import SplineCalibrator

    x, y = _dataset(1, n=600)
    cal = SplineCalibrator(alpha=alpha).fit(x, y)

    grid = np.linspace(x.min(), x.max(), 2000)
    fitted = cal.transform(grid)
    assert np.all(np.diff(fitted) >= -1e-10), f"alpha={alpha}: not monotone"


# --------------------------------------------------------------------------- #
# Regression test for A2: stored basis and coefficients must correspond
# --------------------------------------------------------------------------- #


def test_stored_basis_and_coefficients_are_consistent():
    """Coefficient count must match the *stored* basis's design width.

    The previous implementation refit one mutable transformer inside its CV loop
    and stored a reference to it, so the retained knots came from the last fold
    while the coefficients came from the best fold. Nothing detected the mismatch
    because the shapes still lined up -- so this checks the design produced by the
    stored basis, which is the object actually used at predict time.
    """
    from calibre import SplineCalibrator

    x, y = _dataset(2, n=500)
    cal = SplineCalibrator(n_knots=10, degree=3).fit(x, y)

    design = cal.basis_.design(x)
    assert design.shape[1] == cal.coef_.size, (
        f"stored basis produces {design.shape[1]} columns but there are "
        f"{cal.coef_.size} coefficients"
    )


def test_fit_is_deterministic_given_random_state():
    """Same random_state must give an identical curve."""
    from calibre import SplineCalibrator

    x, y = _dataset(3, n=500)
    grid = np.linspace(0, 1, 200)

    a = SplineCalibrator(random_state=0).fit(x, y).transform(grid)
    b = SplineCalibrator(random_state=0).fit(x, y).transform(grid)
    np.testing.assert_allclose(a, b, rtol=0, atol=0)


def test_final_model_is_refit_on_all_data():
    """After CV the model must be refit on the full sample, not kept from a fold.

    Selecting a single fold's fitted model discards 1/cv of the data and picks on
    validation noise. The refit model must therefore differ from every per-fold
    fit on the same split.
    """
    from sklearn.model_selection import StratifiedKFold

    from calibre import SplineCalibrator

    x, y = _dataset(4, n=400)
    cal = SplineCalibrator(n_knots=8, degree=3, alpha=0.1, cv=4, random_state=0)
    cal.fit(x, y)

    grid = np.linspace(0.05, 0.95, 100)
    full = cal.transform(grid)

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
    for train_idx, _ in skf.split(x.reshape(-1, 1), y):
        fold = SplineCalibrator(
            n_knots=8, degree=3, alpha=0.1, cv=4, random_state=0
        ).fit(x[train_idx], y[train_idx])
        assert not np.allclose(full, fold.transform(grid), atol=1e-12), "fold fit"


def test_cross_validation_selects_alpha():
    """With alpha="auto" the class must actually choose, and record the choice."""
    from calibre import SplineCalibrator

    x, y = _dataset(5, n=800)
    cal = SplineCalibrator(alpha="auto", cv=4, random_state=0).fit(x, y)

    assert hasattr(cal, "alpha_"), "the selected alpha must be recorded as alpha_"
    assert cal.alpha_ >= 0
    # An explicitly supplied alpha must be honored verbatim.
    fixed = SplineCalibrator(alpha=3.0, random_state=0).fit(x, y)
    assert fixed.alpha_ == 3.0


def test_identity_link_cv_matches_unclipped_squared_error():
    """Identity-link selection must score the model it ultimately returns.

    The old path clipped validation predictions into ``[0, 1]`` and fed them to
    Bernoulli log loss even when the requested identity-link fit and its targets
    were unbounded. This independently fits every public fixed candidate and
    compares the selected pair against out-of-fold squared error.
    """
    from sklearn.model_selection import KFold

    from calibre import SplineCalibrator

    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0.0, 1.0, 80))
    y = 2.0 + 4.0 * x + rng.normal(0.0, 2.0, x.size)
    folds = list(KFold(n_splits=3, shuffle=True, random_state=0).split(x))

    scores = {}
    for n_knots in (5, 10, 20):
        for alpha in (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            squared_error = 0.0
            for train, validation in folds:
                fixed = SplineCalibrator(
                    n_knots=n_knots,
                    alpha=alpha,
                    link="identity",
                    clip_output=False,
                ).fit(x[train], y[train])
                residual = fixed.transform(x[validation]) - y[validation]
                squared_error += float(np.sum(residual**2))
            scores[(n_knots, alpha)] = squared_error

    expected = min(scores, key=scores.get)
    selected = SplineCalibrator(
        link="identity", clip_output=False, cv=3, random_state=0
    ).fit(x, y)

    assert (selected.n_knots_, selected.alpha_) == expected


def test_cross_validation_does_not_return_an_arbitrary_failed_candidate():
    """If every fold fit fails, selection has no defensible answer."""
    from calibre import SplineCalibrator

    with pytest.raises(ValueError, match="every candidate failed to fit"):
        SplineCalibrator(link="identity", clip_output=False).fit(
            np.array([0.1, 0.9]), np.array([-1.0, 2.0])
        )


# --------------------------------------------------------------------------- #
# Optimality, against an independent solver
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("alpha", [0.0, 0.05, 1.0])
def test_identity_link_attains_the_constrained_optimum(alpha):
    """The identity-link solve must match CVXPY on the same problem.

    CVXPY is reliable at this size, so it is a genuine independent check that the
    bounded least-squares formulation reaches the constrained optimum rather than
    merely producing a feasible point.
    """
    import cvxpy as cp

    from calibre._core import fit_monotone_spline, monotone_spline_basis

    x, y = _dataset(6, n=300)
    basis = monotone_spline_basis(n_knots=10, degree=3, knots="quantile")
    basis.fit(x)
    M = basis.design(x)
    w = np.ones_like(y)
    p = M.shape[1]

    intercept, delta = fit_monotone_spline(
        M, y, sample_weight=w, alpha=alpha, link="identity"
    )

    theta = cp.Variable(1)
    d = cp.Variable(p)
    eta = theta + M @ d
    obj = cp.sum(cp.multiply(w, cp.square(eta - y))) / np.sum(w)
    if alpha > 0 and p > 1:
        obj = obj + alpha * cp.sum_squares(cp.diff(d))
    prob = cp.Problem(cp.Minimize(obj), [d >= 0])
    prob.solve(solver=cp.CLARABEL)

    def objective(b0, dd):
        e = b0 + M @ dd
        val = float(np.sum(w * (e - y) ** 2) / np.sum(w))
        if alpha > 0 and p > 1:
            val += alpha * float(np.sum(np.diff(dd) ** 2))
        return val

    ours = objective(intercept, delta)
    ref = objective(float(theta.value[0]), np.asarray(d.value))
    assert ours <= ref + 1e-6 * max(1.0, abs(ref)), f"{ours:.8f} > CVXPY {ref:.8f}"


@pytest.mark.parametrize("link", ["identity", "logit"])
def test_low_level_solver_rejects_nonfinite_alpha(link):
    """NaN is not a non-negative smoothing penalty."""
    from calibre._core import fit_monotone_spline

    with pytest.raises(ValueError, match="finite and non-negative"):
        fit_monotone_spline(
            np.ones((4, 2)), np.array([0.0, 0.0, 1.0, 1.0]), alpha=np.nan, link=link
        )


@pytest.mark.parametrize(
    ("link", "solver_name", "message"),
    [
        ("identity", "lsq_linear", "bounded least-squares optimization failed"),
        ("logit", "minimize", "L-BFGS-B optimization failed"),
    ],
)
def test_low_level_solver_does_not_return_a_failed_result(
    monkeypatch, link, solver_name, message
):
    """A finite iterate is not a solution when SciPy reports nonconvergence."""
    from types import SimpleNamespace

    import scipy.optimize

    from calibre._core import fit_monotone_spline

    failed = SimpleNamespace(
        success=False,
        status=0,
        message="iteration limit reached",
        x=np.zeros(3),
    )
    monkeypatch.setattr(scipy.optimize, solver_name, lambda *args, **kwargs: failed)

    with pytest.raises(RuntimeError, match=message):
        fit_monotone_spline(
            np.ones((4, 2)),
            np.array([0.0, 0.0, 1.0, 1.0]),
            alpha=0.1,
            link=link,
        )


def test_links_agree_closely_on_log_loss():
    """Both links must land in the same place, since both are near-optimal.

    The tempting assertion -- "fitting the proper score wins on the proper score"
    -- is empirically false here, and worth recording rather than asserting away.
    Measured over 30 held-out splits with each link choosing its own ``alpha`` by
    cross-validation, ``identity`` won on log-loss 20 times out of 30 (mean 0.46494
    against 0.46542). The gap is ~0.1%, i.e. both links recover essentially the
    same monotone curve.

    A shared ``alpha`` would not even be a fair comparison: logit coefficients are
    in log-odds units, so the same penalty is far stronger on that scale.

    ``logit`` remains the default for reasons other than accuracy -- it returns
    probabilities in the open interval with no clipping, which matters whenever the
    output is fed to a log-loss-based downstream step.
    """
    from sklearn.metrics import log_loss

    from calibre import SplineCalibrator

    x, y = _dataset(7, n=1500)
    eps = 1e-6
    scores = {}
    for link in LINKS:
        f = SplineCalibrator(link=link, random_state=0).fit_transform(x, y)
        scores[link] = log_loss(y, np.clip(f, eps, 1 - eps))

    best = min(scores.values())
    for link, value in scores.items():
        assert value <= best * 1.05, f"{link} exceeds 5% loss margin: {scores}"


def test_monotone_spline_solver_rejects_invalid_weights():
    """The low-level spline solver should not optimize an invalid objective."""
    from calibre._core import fit_monotone_spline, monotone_spline_basis

    x, y = _dataset(17, n=100)
    basis = monotone_spline_basis(n_knots=5, degree=3).fit(x)

    with pytest.raises(ValueError, match="finite non-negative"):
        fit_monotone_spline(
            basis.design(x), y, sample_weight=np.r_[np.ones(99), np.nan]
        )

    with pytest.raises(ValueError, match="at least one positive"):
        fit_monotone_spline(basis.design(x), y, sample_weight=np.zeros_like(y))


# --------------------------------------------------------------------------- #
# Boundary behavior, ranges, and scale
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("link", LINKS)
def test_extrapolation_is_constant(link):
    """Outside the fitted range the curve must flatten, not diverge."""
    from calibre import SplineCalibrator

    x, y = _dataset(8, n=400)
    cal = SplineCalibrator(link=link, alpha=0.1).fit(x, y)

    lo = cal.transform(np.array([x.min() - 5.0, x.min() - 1.0, x.min()]))
    hi = cal.transform(np.array([x.max(), x.max() + 1.0, x.max() + 5.0]))
    np.testing.assert_allclose(lo, lo[-1], atol=1e-9)
    np.testing.assert_allclose(hi, hi[0], atol=1e-9)


def test_logit_link_needs_no_clipping():
    """The logistic path returns probabilities in (0, 1) by construction."""
    from calibre import SplineCalibrator

    x, y = _dataset(9, n=800)
    f = SplineCalibrator(link="logit", clip_output=False, alpha=0.1).fit_transform(x, y)
    assert np.all(f > 0.0), f"minimum {f.min()} is not above 0"
    assert np.all(f < 1.0), f"maximum {f.max()} is not below 1"


@pytest.mark.parametrize("link", LINKS)
def test_clip_output_bounds_the_range(link):
    """With clipping on, output is inside [0, 1] for either link."""
    from calibre import SplineCalibrator

    x, y = _dataset(10, n=500)
    f = SplineCalibrator(link=link, clip_output=True, alpha=0.1).fit_transform(x, y)
    assert f.min() >= 0.0
    assert f.max() <= 1.0


@pytest.mark.parametrize("cls_name", ["SplineCalibrator"])
def test_scales_to_100k_without_degrading(cls_name):
    """Large n must fit quickly and still honor alpha.

    The previous pinned spline implementation put one parameter per unique score;
    above a few thousand its solve stopped converging and it silently fell back to
    unpenalized isotonic regression, so alpha became a no-op on exactly the sizes
    where smoothing matters. A fixed basis has no such regime.
    """
    import time

    import calibre

    cls = getattr(calibre, cls_name)
    rng = np.random.default_rng(11)
    n = 100_000
    x = np.sort(rng.random(n))
    y = (rng.random(n) < x).astype(float)

    start = time.perf_counter()
    cal = cls(alpha=1.0).fit(x, y)
    elapsed = time.perf_counter() - start

    assert elapsed < 20.0, f"{cls_name} took {elapsed:.1f}s at n={n}"

    fitted = cal.transform(x)
    assert np.all(np.diff(fitted) >= -1e-10), "not monotone at scale"
    # A staircase would collapse to a handful of levels; a smooth fit should not.
    assert len(np.unique(np.round(fitted, 9))) > 100, (
        "fit collapsed to a near-constant curve, which is what the silent "
        "fallback used to look like"
    )


def test_pinned_spline_alpha_preserves_mean_calibration():
    """Raising alpha must not deflate the predictions.

    A ridge-toward-zero penalty drives E[beta] to 0 as alpha grows. A roughness
    penalty leaves straight lines alone, so the mean must track the base rate.
    """
    from calibre import SplineCalibrator

    x, y = _dataset(12, n=2000)
    base = float(y.mean())
    for alpha in (0.0, 0.1, 1.0, 10.0, 1000.0):
        f = SplineCalibrator(alpha=alpha).fit_transform(x, y)
        assert abs(float(f.mean()) - base) < 0.05, f"{alpha=}, {f.mean()=}, {base=}"


# --------------------------------------------------------------------------- #
# scikit-learn contract
# --------------------------------------------------------------------------- #


def _same_params(a: dict, b: dict) -> bool:
    """Compare two get_params() mappings elementwise.

    ``==`` is not enough: some calibrators take array-valued parameters (CDI's
    ``thresholds``), and comparing those with ``==`` yields an array, which
    ``assert`` cannot evaluate.

    Parameters
    ----------
    a
        Parameters before fitting.
    b
        Parameters after fitting.

    Returns
    -------
    bool
        True if every parameter is unchanged.
    """
    if a.keys() != b.keys():
        return False
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


@pytest.mark.parametrize("cls_name", ALL_CALIBRATORS)
def test_fit_does_not_mutate_constructor_params(cls_name):
    """fit() must leave get_params() untouched, or clone/GridSearchCV break.

    Fitting must not rewrite constructor arguments, or a cloned estimator will
    not match the one it was cloned from.
    """
    x, y = _dataset(13, n=300)

    cal = _make_calibrator(cls_name)
    before = dict(cal.get_params())
    cal.fit(x, y)
    assert _same_params(before, cal.get_params())


@pytest.mark.parametrize("cls_name", ALL_CALIBRATORS)
def test_fit_does_not_mutate_out_of_range_params(cls_name):
    """Out-of-range arguments are corrected for the fit, not written back.

    The coercion path is the one that mutated state, so it needs its own case:
    passing valid values would never have caught the original bug.
    """
    from sklearn.base import clone

    x, y = _dataset(15, n=300)

    # Only some calibrators take these; the rest exercise the default path.
    kwargs = {}
    params = _make_calibrator(cls_name).get_params()
    if "poly_order" in params:
        kwargs["poly_order"] = 0
    if "min_window" in params:
        kwargs["min_window"] = 1

    cal = _make_calibrator(cls_name, **kwargs)
    before = dict(cal.get_params())
    cal.fit(x, y)
    assert _same_params(before, cal.get_params())
    assert _same_params(before, clone(cal).get_params())


@pytest.mark.parametrize("cls_name", ["SplineCalibrator"])
def test_transform_before_fit_raises(cls_name):
    """Predicting before fitting must fail clearly."""
    import calibre

    cls = getattr(calibre, cls_name)
    with pytest.raises(AttributeError, match="must be fitted before transform"):
        cls().transform(np.array([0.1, 0.5]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_knots": 2},
        {"n_knots": 5.5},
        {"degree": 0},
        {"degree": "3"},
        {"alpha": -1.0},
        {"link": "probit"},
        {"knots": "spaced"},
        {"cv": 1},
        {"cv": 2.5},
        {"max_cv_samples": 100.5},
    ],
)
def test_invalid_params_rejected_by_fit(kwargs):
    """Bad configuration must raise at fit time rather than produce a fit."""
    from calibre import SplineCalibrator

    x, y = _dataset(14, n=200)
    with pytest.raises(ValueError, match=r"(?i)must be"):
        SplineCalibrator(**kwargs).fit(x, y)


@pytest.mark.parametrize(
    ("sample_weight", "match"),
    [
        (np.ones(199), "same shape"),
        (np.r_[np.ones(199), np.nan], "finite non-negative"),
        (np.r_[np.ones(199), -1.0], "finite non-negative"),
        (np.zeros(200), "at least one positive"),
    ],
)
def test_spline_calibrator_rejects_malformed_sample_weights(sample_weight, match):
    """Spline fitting and its CV search need valid observation weights."""
    from calibre import SplineCalibrator

    x, y = _dataset(16, n=200)
    with pytest.raises(ValueError, match=match):
        SplineCalibrator(alpha="auto", cv=4).fit(x, y, sample_weight=sample_weight)


@pytest.mark.parametrize(
    "cls_name",
    ["SplineCalibrator"],
)
def test_weighted_knot_placement_ignores_zero_mass_and_stays_monotone(cls_name):
    """Zero-weight rows and concentrated mass must not degenerate the I-spline."""
    import calibre

    cls = getattr(calibre, cls_name)
    kwargs = {"alpha": 0.1, "n_knots": 10, "link": "identity", "clip_output": False}
    positive_x = np.linspace(0.0, 0.2, 5)
    positive_y = 1.0 + positive_x
    zero_x = np.linspace(0.21, 1.0, 15)
    zero_y = np.linspace(10.0, -10.0, zero_x.size)
    grid = np.linspace(-0.1, 1.0, 200)

    baseline = cls(**kwargs).fit(positive_x, positive_y).transform(grid)
    weighted = (
        cls(**kwargs)
        .fit(
            np.r_[positive_x, zero_x],
            np.r_[positive_y, zero_y],
            sample_weight=np.r_[np.ones(positive_x.size), np.zeros(zero_x.size)],
        )
        .transform(grid)
    )
    np.testing.assert_allclose(weighted, baseline, atol=1e-10)
    assert np.all(np.diff(weighted) >= -1e-12)

    concentrated = (
        cls(**kwargs)
        .fit(
            np.linspace(0.0, 1.0, 20),
            np.linspace(1.0, 2.0, 20),
            sample_weight=np.r_[1000.0, np.ones(19)],
        )
        .transform(grid)
    )
    assert np.all(np.diff(concentrated) >= -1e-12)


def test_weighted_spline_basis_ignores_zero_mass_and_stays_monotone():
    """The shared basis must remain valid when weighted quantiles collapse."""
    from calibre._core import monotone_spline_basis

    positive_x = np.linspace(0.0, 0.2, 5)
    zero_x = np.linspace(0.21, 1.0, 15)
    full_x = np.r_[positive_x, zero_x]
    weights = np.r_[np.ones(positive_x.size), np.zeros(zero_x.size)]
    grid = np.linspace(-0.1, 1.0, 200)

    baseline = monotone_spline_basis(n_knots=10).fit(positive_x)
    weighted = monotone_spline_basis(n_knots=10).fit(full_x, sample_weight=weights)

    np.testing.assert_allclose(weighted.design(grid), baseline.design(grid), atol=1e-12)
    assert np.all(np.diff(weighted.design(grid), axis=0) >= -1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.1, 10.0])
def test_constant_weight_scale_does_not_change_spline_fit(alpha):
    """Weight units cannot alter knot placement or regularization strength."""
    from calibre._core import monotone_spline_basis

    x = np.array([0.0025, 0.1225, 0.4225, 0.9025])
    y = np.array([0.0, 0.2, 0.6, 1.0])
    grid = np.linspace(0.0, 1.0, 101)

    unit_basis = monotone_spline_basis(n_knots=3).fit(x, sample_weight=np.ones(x.size))
    scaled_basis = monotone_spline_basis(n_knots=3).fit(
        x, sample_weight=np.full(x.size, 2.0)
    )
    np.testing.assert_allclose(scaled_basis.design(grid), unit_basis.design(grid))

    for cls_name in ("SplineCalibrator",):
        import calibre

        cls = getattr(calibre, cls_name)
        kwargs = {
            "alpha": alpha,
            "n_knots": 3,
            "link": "identity",
            "clip_output": False,
        }
        unit = cls(**kwargs).fit(x, y, sample_weight=np.ones(x.size)).transform(grid)
        scaled = (
            cls(**kwargs).fit(x, y, sample_weight=np.full(x.size, 2.0)).transform(grid)
        )
        np.testing.assert_allclose(scaled, unit, atol=1e-8)


@pytest.mark.parametrize("cls_name", ["SplineCalibrator"])
def test_zero_weight_out_of_domain_target_is_ignored(cls_name):
    """A target carrying no mass cannot invalidate a Bernoulli fit."""
    import calibre

    cls = getattr(calibre, cls_name)
    kwargs = {"alpha": 0.1, "n_knots": 5, "link": "logit"}
    x = np.linspace(0.1, 0.9, 8)
    y = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    grid = np.linspace(0.0, 1.0, 100)

    baseline = cls(**kwargs).fit(x, y).transform(grid)
    weighted = (
        cls(**kwargs)
        .fit(
            np.r_[x, 0.5],
            np.r_[y, 2.0],
            sample_weight=np.r_[np.ones(x.size), 0.0],
        )
        .transform(grid)
    )

    np.testing.assert_allclose(weighted, baseline, atol=1e-10)


# --------------------------------------------------------------------------- #
# Monotonicity under tied scores
# --------------------------------------------------------------------------- #


def _tied_dataset(seed: int, n: int = 600, decimals: int = 2):
    """Generate scores with heavy ties, as a rounded or binned model produces.

    Parameters
    ----------
    seed
        Random seed.
    n
        Number of observations.
    decimals
        Rounding applied to the scores; fewer decimals means more ties.

    Returns
    -------
    tuple of ndarray
        Scores with repeated values, and binary labels.
    """
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(0.0, 1.0, n), decimals)
    y = rng.binomial(1, x).astype(float)
    return x, y


@pytest.mark.parametrize("cls_name", MONOTONE_CALIBRATORS)
@pytest.mark.parametrize("decimals", [1, 2])
def test_monotone_under_tied_scores(cls_name, decimals):
    """Tied input scores must not break monotonicity.

    Tied scores are the ordinary case in calibration -- tree ensembles and any
    rounded or binned score produce them. Every interpolation-based calibrator
    must pool them before constructing its curve.

    Zero violations, not a tolerance: every calibrator here is monotone by
    construction.
    """
    x, y = _tied_dataset(seed=7, decimals=decimals)

    cal = _make_calibrator(cls_name).fit(x, y)
    grid = np.linspace(0.0, 1.0, 4000)
    diffs = np.diff(cal.transform(grid))

    n_violations = int((diffs < -1e-9).sum())
    assert n_violations == 0, (
        f"{cls_name} produced {n_violations} violations on tied scores "
        f"(decimals={decimals}), worst {diffs.min():+.6f}"
    )


@pytest.mark.parametrize(
    "cls_name",
    # Calibrators that select hyperparameters by cross-validation are excluded:
    # KFold assigns folds by row position, so shuffling legitimately changes
    # which candidate wins. That is CV behavior, not tie handling.
    # Automatic spline selection depends on the CV row partition.
    [
        c
        for c in ALL_CALIBRATORS
        if c not in {"NearlyIsotonicCalibrator", "SplineCalibrator"}
    ],
)
def test_ties_do_not_depend_on_input_order(cls_name):
    """Shuffling the training rows must not change the fit.

    An interpolant built on duplicated abscissae keeps whichever tied point
    survived the sort, which makes the result depend on row order. Pooling ties
    first removes that dependence.
    """
    x, y = _tied_dataset(seed=11)

    grid = np.linspace(0.0, 1.0, 500)
    first = _make_calibrator(cls_name).fit(x, y).transform(grid)

    rng = np.random.default_rng(3)
    perm = rng.permutation(len(x))
    second = _make_calibrator(cls_name).fit(x[perm], y[perm]).transform(grid)

    np.testing.assert_allclose(first, second, atol=1e-9)


def test_logit_auto_floor_on_a_separated_basis():
    """The first basis function affects only zeros in this ten-knot fit."""
    from calibre import SplineCalibrator

    rng = np.random.default_rng(3)
    x = rng.random(600)
    y = (rng.random(x.size) < x**3).astype(float)
    cal = SplineCalibrator(n_knots=10).fit(x, y)
    support = 1.0 - cal.basis_.design(x)[:, 0] > 1e-12
    assert support.any()
    assert np.all(y[support] == 0.0)
    assert cal.alpha_ >= 1e-5


def test_logit_auto_selection_is_well_posed_under_low_tail_separation():
    """Compare the selected basis and penalty with an independent convex fit."""
    import cvxpy as cp

    from calibre import SplineCalibrator

    rng = np.random.default_rng(0)
    n = 3000
    x = rng.random(n)
    y = (rng.random(n) < x**3).astype(float)

    cal = SplineCalibrator().fit(x, y)
    M = cal.basis_.design(x)

    assert cal.alpha_ > 0.0
    assert np.isfinite(cal.intercept_)

    p = M.shape[1]
    theta = cp.Variable()
    d = cp.Variable(p)
    eta = theta + M @ d
    # For y=1, softplus(-eta) avoids subtracting eta from softplus(eta).
    # Scale both terms by n to keep the loss coefficients at unit scale.
    loss = cp.sum(cp.logistic(cp.multiply(1 - 2 * y, eta)))
    obj = loss + n * cal.alpha_ * cp.sum_squares(cp.diff(d))
    problem = cp.Problem(cp.Minimize(obj), [d >= 0])
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == cp.OPTIMAL

    assert cal.intercept_ == pytest.approx(float(theta.value), abs=1e-2)


@pytest.mark.parametrize("link", ["identity", "logit"])
def test_dominant_weight_does_not_flatten_other_group(link):
    """Two ordered group means are feasible and minimize both losses exactly."""
    from scipy.special import expit

    from calibre._core import fit_monotone_spline

    design = np.array([[0.0], [1.0], [1.0]])
    intercept, coef = fit_monotone_spline(
        design,
        np.array([0.1, 0.7, 0.9]),
        sample_weight=np.array([1e9, 1.0, 1.0]),
        alpha=0.0,
        link=link,
    )
    eta = intercept + design @ coef
    pred = expit(eta) if link == "logit" else eta
    np.testing.assert_allclose(pred, [0.1, 0.8, 0.8], atol=1e-5)


@pytest.mark.parametrize("link", ["identity", "logit"])
@pytest.mark.parametrize("dominant", [0, 1, 2])
def test_equal_increments_minimize_weighted_penalized_loss(link, dominant):
    """On both scales, the exact fit has zero penalty for any positive weights."""
    from scipy.special import expit

    from calibre._core import fit_monotone_spline

    design = np.array([[0, 0], [1, 0], [1, 1]], dtype=float)
    y = np.array([0.1, 0.5, 0.9])
    weights = np.ones(3)
    weights[dominant] = 1e9
    intercept, coef = fit_monotone_spline(
        design, y, sample_weight=weights, alpha=1e-5, link=link
    )
    eta = intercept + design @ coef
    np.testing.assert_allclose(expit(eta) if link == "logit" else eta, y, atol=1e-5)


@pytest.mark.parametrize("reverse", [False, True])
def test_binary_logit_preserves_light_group_with_one_heavy_observation(reverse):
    """A two-level fit must recover both empirical frequencies in either tail."""
    from scipy.special import expit

    from calibre._core import fit_monotone_spline

    design = np.array([[0], [0], [1], [1]], dtype=float)
    y = np.array([0.0, 1.0, 0.0, 1.0])
    weights = np.array([3.0, 1.0, 1.0, 1e8])
    if reverse:
        weights = weights[::-1]
    expected = np.array(
        [
            np.average(g, weights=w)
            for g, w in zip(np.split(y, 2), np.split(weights, 2), strict=True)
        ]
    )
    intercept, coef = fit_monotone_spline(
        design, y, sample_weight=weights, alpha=0.0, link="logit"
    )
    pred = expit(intercept + design @ coef)
    np.testing.assert_allclose(pred[::2], expected, atol=1e-6)


def test_splitting_heavy_observation_preserves_fixed_logit_fit():
    """Duplicating a row with half its weight preserves the entire objective."""
    from calibre import SplineCalibrator

    rng = np.random.default_rng(0)
    x = rng.random(200)
    y = (rng.random(x.size) < x).astype(float)
    w = np.ones_like(x)
    w[0] = 1e8
    grid = np.linspace(0, 1, 101)

    def predict(x, y, w):
        model = SplineCalibrator(n_knots=5, alpha=0.01, knots="uniform")
        return model.fit(x, y, sample_weight=w).transform(grid)

    single = predict(x, y, w)
    w[0] /= 2
    split = predict(np.r_[x, x[0]], np.r_[y, y[0]], np.r_[w, w[0]])
    np.testing.assert_allclose(single, split, atol=1e-6)


@pytest.mark.parametrize("mixed_tie", [False, True])
def test_two_heavy_events_beat_a_feasible_nonflat_curve(mixed_tie):
    """A successful solve must beat a feasible increasing curve on the same basis."""
    from calibre import SplineCalibrator

    x = np.linspace(0.001, 0.999, 400)
    y = np.random.default_rng(42).binomial(1, x).astype(float)
    w = np.ones(x.size)
    w[[200, 380]] = 1e8
    y[[200, 380]] = 1
    if mixed_tie:
        x = np.append(x, x[30])
        y = np.append(y, 1 - y[30])
        w = np.append(w, 1.0)
    model = SplineCalibrator(n_knots=5, alpha=1e-5).fit(x, y, sample_weight=w)
    design = model.basis_.design(x)

    def loss(intercept, increments):
        eta = intercept + design @ increments
        log_loss = np.average(np.logaddexp(0, (1 - 2 * y) * eta), weights=w)
        return log_loss + model.alpha_ * np.sum(np.diff(increments) ** 2)

    # Equal increments incur no penalty. Center the curve below the first
    # heavy event so both heavy observations receive high probabilities.
    delta = np.full_like(model.coef_, 10.0)
    assert loss(model.intercept_, model.coef_) <= loss(14 - design[200] @ delta, delta)


def test_weighted_logit_is_invariant_to_row_order():
    """Fixed settings and unique scores define the same objective after sorting."""
    from calibre import SplineCalibrator

    rng = np.random.default_rng(62)
    x = rng.random(15)
    y = (rng.random(x.size) < x).astype(float)
    w = 10.0 ** rng.uniform(-8, 8, x.size)

    def fit(order):
        model = SplineCalibrator(alpha=1, n_knots=20, degree=1)
        return model.fit(x[order], y[order], sample_weight=w[order]).transform(x)

    np.testing.assert_allclose(fit(np.arange(x.size)), fit(np.argsort(x)), atol=1e-8)


def test_tied_identity_targets_preserve_finite_weight_rescaling():
    """The total is finite even though multiplying a raw weight by 30 overflows."""
    from calibre import SplineCalibrator

    x = np.repeat([0.0, 0.5, 1.0], 2)
    y = 10 + 20 * x
    model = SplineCalibrator(link="identity", clip_output=False, alpha=0, n_knots=3)
    with np.errstate(over="raise"):
        fitted = model.fit(x, y, sample_weight=np.full_like(x, 1e307))
    np.testing.assert_allclose(fitted.transform(x), y, atol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_flat_spline_preserves_ranking_with_original_score_as_tiebreaker(seed):
    """Rounding on a plateau must not decide who clears a capacity cutoff."""
    from calibre import SplineCalibrator

    rng = np.random.default_rng(seed)
    s = rng.uniform(0.0, 1.0, 2000)
    p = np.clip(s + 0.25 * np.sin(2 * np.pi * s), 0.01, 0.99)
    cal = SplineCalibrator().fit(s, rng.binomial(1, p))

    x = rng.uniform(0.0, 1.0, 2000)
    fitted = cal.transform(x)
    order = np.argsort(x)
    assert np.all(np.diff(fitted[order]) >= 0.0)
    np.testing.assert_array_equal(cal.transform(x[order]), fitted[order])
    np.testing.assert_array_equal(np.lexsort((-x, -fitted)), np.argsort(-x))
