"""The Exp fit (a + b*exp(c*(x - x0))) on decays over wide ranges. With the
optimiser on the raw parameters it used to end with c around +1000 and a nan
chi-square: b and c differ by many orders of magnitude, and the first step
sent c where exp overflows."""

import pathlib
import sys

import numpy as np
import pytest

GUI = pathlib.Path(__file__).resolve().parents[2] / "gui"
sys.path.insert(0, str(GUI))

from fit_exp_creator import ExpFitBuilder  # noqa: E402
from fit_function import FitRequest  # noqa: E402


def nll(p, x, y):
    pred = np.maximum(p[0] + p[1] * np.exp(p[2] * (x - x[0])), 1e-10)
    return -np.sum(y * np.log(pred) - pred)


def fit(x, y, seeds=()):
    params = list(seeds) + [None] * (20 - len(seeds))
    return ExpFitBuilder()().run(
        FitRequest(x=x, y=y, xmin=x[0], xmax=x[-1], params=params))


CASES = [
    # bins, bin width, first x, tau, a, b
    (16384, 1.0, 0.0, 3000.0, 1.0, 50.0),
    (4096, 1.0, 0.0, 400.0, 0.0, 20000.0),
    (2000, 1.0, 1000.0, 300.0, 0.5, 10.0),
    (800, 10.0, 0.0, 1500.0, 3.0, 300.0),
    (4096, 0.1, 1000.0, 35.44, 1.5, 14740.9),  # data-driven offset came out < 0
    (200, 1.0, 0.0, 30.0, 10.0, 1e5),
]


@pytest.mark.parametrize("bins,width,x0,tau,a,b", CASES)
def test_decay_is_fitted(bins, width, x0, tau, a, b):
    rng = np.random.default_rng(bins)
    x = x0 + width * (np.arange(bins) + 0.5)
    truth = np.array([a, b, -1.0 / tau])
    y = rng.poisson(truth[0] + truth[1] * np.exp(truth[2] * (x - x[0]))).astype(float)

    res = fit(x, y)

    assert np.all(np.isfinite(res.params))
    assert np.isfinite(res.redchi) and res.redchi < 1.5
    assert nll(res.params, x, y) <= nll(truth, x, y) + 1e-3
    assert abs(res.params[2] - truth[2]) < 0.1 * abs(truth[2])
    assert res.curve is not None and len(res.param_lines) == 3


def test_rising_exponential_is_fitted():
    rng = np.random.default_rng(7)
    x = np.arange(1000) + 0.5
    truth = np.array([5.0, 20.0, 1.0 / 300])
    y = rng.poisson(truth[0] + truth[1] * np.exp(truth[2] * (x - x[0]))).astype(float)

    res = fit(x, y)

    assert nll(res.params, x, y) <= nll(truth, x, y) + 1e-3
    assert abs(res.params[2] - truth[2]) < 0.1 * truth[2]


def test_errors_cover_the_truth_for_a_slow_decay():
    """The error on c used to come out ~1000 times too small when the decay
    is slower than the fit range: the Fisher matrix was inverted in raw units."""
    rng = np.random.default_rng(3)
    x = np.arange(1000) * 10.0 + 5.0
    truth_c = -1.0 / 14736.0
    pulls = []
    for _ in range(40):
        y = rng.poisson(10.8 + 47142.5 * np.exp(truth_c * (x - x[0]))).astype(float)
        res = fit(x, y)
        e = np.exp(res.params[2] * (x - x[0]))
        pred = res.params[0] + res.params[1] * e
        # the reported line is rounded to 6 decimals; recompute the error
        scale = np.array([y.max(), y.max(), 1.0 / (x[-1] - x[0])])
        J = np.column_stack([np.ones_like(x), e, res.params[1] * e * (x - x[0])]) * scale
        err = np.sqrt(np.linalg.inv((J / pred[:, None]).T @ J)[2, 2]) * scale[2]
        pulls.append((res.params[2] - truth_c) / err)
    pulls = np.abs(pulls)
    assert np.mean(pulls < 2) > 0.8
    assert np.max(pulls) < 5


def test_panel_seeds_are_used_as_starting_values():
    rng = np.random.default_rng(11)
    x = np.arange(500) + 0.5
    y = rng.poisson(2 + 800 * np.exp(-(x - x[0]) / 80)).astype(float)

    f = ExpFitBuilder()()
    f.set_initial_parameters(x, y, [3.0, 700.0, -0.02] + [None] * 17)
    assert f.p_init == [3.0, 700.0, -0.02]

    res = fit(x, y, seeds=[3.0, 700.0, -0.02])
    assert abs(res.params[2] + 1 / 80) < 0.05 / 80


def test_start_draws_the_curve_and_reports_parameters():
    """The seven-argument start() the fit manager calls."""
    class Axis:
        def plot(self, xs, ys, style):
            self.xs, self.ys = xs, ys

            class Line:
                pass
            return (Line(),)

    rng = np.random.default_rng(5)
    x = np.arange(2000) + 0.5
    y = rng.poisson(1 + 500 * np.exp(-(x - x[0]) / 400)).astype(float)
    ax, out = Axis(), []
    line = ExpFitBuilder()().start(x, y, x[0], x[-1], [None] * 20, ax, out)

    assert line is not None and np.isfinite(line.redchi)
    assert out[0].startswith("[stats]")
    assert [s.split(":")[0] for s in out[1:]] == ["Par[0]", "Par[1]", "Par[2]"]
    assert "nan" not in " ".join(out)
    assert np.all(np.isfinite(ax.ys))
