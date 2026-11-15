"""Gradient checks and a memorisation test for the NumPy MLP (PROTOCOL.md §5).

float64, random biases (to avoid ReLU kinks), relative error < 1e-5.
Run: python -m tests.test_mlp_numpy
"""
import numpy as np

from src.mlp_numpy import (Adam, backward, forward, infonce, init_params, l2_backward,
                           l2_forward)

rng = np.random.default_rng(0)
EPS = 1e-6
TAU = 0.1


def rel_err(a, b):
    return np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-12))


def numeric_grad(f, x):
    """Central differences: nudge each number up and down, watch the loss."""
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + EPS
        up = f()
        x[i] = old - EPS
        down = f()
        x[i] = old
        g[i] = (up - down) / (2 * EPS)
    return g


def test_l2_gradient():
    v = rng.normal(size=(5, 6))
    w = rng.normal(size=(5, 6))                       # loss = sum(w * e), so dLoss/de = w
    e, norm = l2_forward(v)
    analytic = l2_backward(w, e, norm)
    numeric = numeric_grad(lambda: float((w * l2_forward(v)[0]).sum()), v)
    err = rel_err(analytic, numeric)
    assert err < 1e-5, err
    return err


def test_infonce_gradient():
    E = l2_forward(rng.normal(size=(8, 6)))[0]
    _, analytic, _ = infonce(E, TAU)
    numeric = numeric_grad(lambda: infonce(E, TAU)[0], E)
    err = rel_err(analytic, numeric)
    assert err < 1e-5, err
    return err


def test_full_chain_gradient():
    params = init_params(12, 10, 6, rng, np.float64)
    params["b1"] = rng.normal(0, 0.5, 10)               # random biases: stay away from ReLU kinks
    params["b2"] = rng.normal(0, 0.5, 6)
    X = rng.normal(size=(8, 12))

    def loss():
        return infonce(forward(params, X)[0], TAU)[0]

    e, cache = forward(params, X)
    _, dE, _ = infonce(e, TAU)
    analytic = backward(params, cache, dE)
    worst = 0.0
    for k in params:
        err = rel_err(analytic[k], numeric_grad(loss, params[k]))
        assert err < 1e-5, (k, err)
        worst = max(worst, err)
    return worst


def test_memorises_a_small_batch():
    """Sanity check: with random data and random pairs, a correct model+optimiser must be
    able to memorise one batch. If it cannot, something is wrong in the code."""
    X = rng.normal(size=(16, 12)).astype(np.float32)
    params = init_params(12, 64, 16, rng)
    opt = Adam(params, lr=1e-2, weight_decay=0.0)
    for _ in range(500):
        e, cache = forward(params, X)
        loss, dE, acc = infonce(e, TAU)
        opt.step(params, backward(params, cache, dE))
    assert loss < 0.05 and acc == 1.0, (loss, acc)
    return loss


if __name__ == "__main__":
    for t in (test_l2_gradient, test_infonce_gradient, test_full_chain_gradient,
              test_memorises_a_small_batch):
        value = t()
        label = "final loss" if "memorises" in t.__name__ else "max relative error"
        print(f"PASS {t.__name__:32s} {label} = {value:.2e}")
    print("4 tests passed")
