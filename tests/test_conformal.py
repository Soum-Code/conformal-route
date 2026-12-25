import math

import numpy as np
import pytest

from conformal_route.conformal import (
    ESCALATE_ALL, conformal_quantile, fit_temperature, prediction_sets, regret_threshold, selective_threshold, softmax,
)


def test_quantile_uses_finite_sample_rank():
    scores = np.arange(1, 10) / 10  # n = 9
    assert conformal_quantile(scores, 0.1) == pytest.approx(0.9)  # rank ceil(10 * 0.9) = 9
    assert conformal_quantile(scores, 0.5) == pytest.approx(0.5)
    assert conformal_quantile(scores, 0.05) == math.inf  # rank 10 > n, so every option stays in the set
    assert prediction_sets([[0.9, 0.1]], math.inf).all()


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(20000, 4))
    labels = np.array([rng.choice(4, p=p) for p in softmax(z)])
    assert fit_temperature(3 * z, labels) == pytest.approx(3, rel=0.05)


def brute_force_regret_threshold(conf, regret, alpha):
    for lam in [-1.0, *np.unique(conf), 1.0]:
        if ((regret & (conf > lam)).sum() + 1) / (len(conf) + 1) <= alpha:
            return lam
    return ESCALATE_ALL


def test_regret_threshold_matches_definition_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = rng.integers(5, 80)
        conf, regret = rng.integers(1, 10, n) / 10, rng.random(n) < 0.3
        alpha = rng.choice([0.01, 0.05, 0.1, 0.2, 0.5])
        assert regret_threshold(conf, regret, alpha) == brute_force_regret_threshold(conf, regret, alpha)


def synthetic(rng, n):
    """Calibrated small model; the larger model is right 85% of the time, less often on hard questions."""
    conf = rng.uniform(0.25, 1, n)
    small_right = rng.random(n) < conf
    larger_right = rng.random(n) < 0.7 + 0.3 * conf
    return conf, small_right, larger_right


def test_regret_guarantee_holds_on_average():
    rng, alpha, losses, gaps = np.random.default_rng(2), 0.05, [], []
    for _ in range(2000):
        conf, s, l = synthetic(rng, 200)
        lam = regret_threshold(conf, ~s & l, alpha)
        conf, s, l = synthetic(rng, 200)
        local = conf > lam
        losses.append((local & ~s & l).mean())
        gaps.append(l.mean() - np.where(local, s, l).mean())
    assert 0.04 < np.mean(losses) <= alpha + 3 * np.std(losses) / math.sqrt(2000)
    assert np.mean(gaps) <= np.mean(losses)


def test_selective_guarantee_fails_at_most_delta_of_the_time():
    rng, risk, delta, grid = np.random.default_rng(3), 0.2, 0.1, np.linspace(0.3, 0.95, 14)
    violations = certified = 0
    for _ in range(1000):
        conf, s, _ = synthetic(rng, 1000)
        lam = selective_threshold(conf, ~s, risk, delta, grid)
        if lam < 1:
            certified += 1
            violations += 1 - (1 + lam) / 2 > risk  # true local error for uniform confidence above lam
    assert certified > 500
    assert violations / 1000 <= delta


def test_escalates_everything_when_nothing_can_be_certified():
    conf = np.linspace(0.5, 0.99, 50)
    assert regret_threshold(conf, np.zeros(50, bool), 0.01) == ESCALATE_ALL  # 1 / 51 > 0.01
    assert selective_threshold(conf, np.ones(50, bool), 0.1, 0.1, [0.5]) == ESCALATE_ALL
