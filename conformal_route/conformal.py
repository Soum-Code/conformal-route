"""Calibration maths. Definitions and assumptions are in docs/PLAN.md."""

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import binom

ESCALATE_ALL = 1.0  # confidence never exceeds 1, so "confidence > 1" is never true


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=float) / temperature
    return np.exp(z - logsumexp(z, axis=-1, keepdims=True))


def fit_temperature(logits, labels):
    """Temperature minimising negative log-likelihood. Use the tune split only."""
    logits, labels = np.asarray(logits, dtype=float), np.asarray(labels)

    def nll(log_t):
        z = logits / math.exp(log_t)
        return -np.mean(z[np.arange(len(z)), labels] - logsumexp(z, axis=1))

    return math.exp(minimize_scalar(nll, bounds=(-3, 5), method="bounded").x)


def conformal_quantile(scores, alpha):
    """The ceil((n+1)(1-alpha))-th smallest score; infinity if n is too small for alpha."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)  # guard against 0.9 * 10 = 9.000000000000002
    return math.inf if k > n else float(np.sort(scores)[k - 1])


def prediction_sets(probs, q):
    """Boolean matrix: option y is in the set when 1 - p(y|x) <= q."""
    return 1 - np.asarray(probs) <= q


def regret_threshold(confidence, regret, alpha):
    """Conformal risk control. Smallest lambda with (sum of losses + 1) / (n + 1) <= alpha.

    regret[i] is True when the small model is wrong and the larger one is right. Route locally iff confidence > lambda.
    """
    confidence, regret = np.asarray(confidence, dtype=float), np.asarray(regret, dtype=bool)
    n = len(confidence)
    if 1 / (n + 1) > alpha:
        return ESCALATE_ALL
    allowed = math.floor(alpha * (n + 1) - 1 + 1e-9)
    bad = np.sort(confidence[regret])[::-1]
    # At lambda = bad[allowed], only strictly more confident regrets remain, so at most `allowed` of them.
    return -1.0 if len(bad) <= allowed else float(bad[allowed])


def selective_threshold(confidence, wrong, risk, delta, grid):
    """Smallest lambda in a pre-fixed grid whose local error rate is certified <= risk (exact binomial, Bonferroni)."""
    confidence, wrong = np.asarray(confidence, dtype=float), np.asarray(wrong, dtype=bool)
    for lam in np.sort(grid):
        local = confidence > lam
        n_local = int(local.sum())
        if n_local and binom.cdf(int(wrong[local].sum()), n_local, risk) <= delta / len(grid):
            return float(lam)
    return ESCALATE_ALL
