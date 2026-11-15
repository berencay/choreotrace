"""M1: MLP encoder in plain NumPy with hand-written backpropagation (PROTOCOL.md §5).

    X (batch, D) -> Linear -> ReLU -> Linear -> L2-normalise -> E (batch, 128)

Every backward function is the formula derived in the maths lesson:
  part 1  linear layers + ReLU (chain rule)
  part 2  L2 normalisation:   dv = (g - (g.e) e) / |v|
  part 3  InfoNCE:            dS = (P - Y) / N,  dE = (dS + dS^T) E / tau
"""
import numpy as np


# ---------- parameters ----------

def init_params(d_in, d_hidden=512, d_out=128, rng=None, dtype=np.float32):
    """He-normal weights (suited to ReLU), zero biases."""
    rng = rng or np.random.default_rng(0)
    return {
        "W1": (rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden))).astype(dtype),
        "b1": np.zeros(d_hidden, dtype),
        "W2": (rng.normal(0, np.sqrt(2 / d_hidden), (d_hidden, d_out))).astype(dtype),
        "b2": np.zeros(d_out, dtype),
    }


# ---------- part 2: L2 normalisation ----------

def l2_forward(v):
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return v / norm, norm


def l2_backward(g, e, norm):
    """Keep only the part of g perpendicular to e, divided by the length."""
    return (g - (g * e).sum(axis=1, keepdims=True) * e) / norm


# ---------- part 1: MLP forward and backward ----------

def forward(params, X):
    h1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(h1, 0)                        # ReLU
    v = a1 @ params["W2"] + params["b2"]
    e, norm = l2_forward(v)
    return e, {"X": X, "h1": h1, "a1": a1, "e": e, "norm": norm}


def backward(params, cache, dE):
    """Gradients of the loss for every parameter, given dLoss/dE."""
    dv = l2_backward(dE, cache["e"], cache["norm"])
    grads = {"W2": cache["a1"].T @ dv, "b2": dv.sum(axis=0)}
    da1 = dv @ params["W2"].T
    dh1 = da1 * (cache["h1"] > 0)                 # ReLU passes gradient only where h1 > 0
    grads["W1"] = cache["X"].T @ dh1
    grads["b1"] = dh1.sum(axis=0)
    return grads


# ---------- part 3: InfoNCE ----------

def infonce(E, tau):
    """Rows are ordered in pairs (0,1), (2,3), ...: each row's positive is its partner.

    Returns (loss, dLoss/dE, retrieval accuracy within the batch).
    """
    n = len(E)
    S = E @ E.T / tau
    np.fill_diagonal(S, -np.inf)                  # a sample is never its own candidate
    S = S - S.max(axis=1, keepdims=True)          # numerical stability, does not change softmax
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    pos = np.arange(n) ^ 1                        # partner index: 0<->1, 2<->3, ...
    loss = -np.log(P[np.arange(n), pos]).mean()
    G = P.copy()
    G[np.arange(n), pos] -= 1                     # (P - Y)
    G /= n                                        # mean over rows
    dE = (G + G.T) @ E / tau
    acc = float((P.argmax(axis=1) == pos).mean())
    return float(loss), dE, acc


# ---------- optimiser ----------

class Adam:
    """Adam with L2 weight decay on the weight matrices (not on biases)."""

    def __init__(self, params, lr, weight_decay=1e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.wd, self.b1, self.b2, self.eps, self.t = lr, weight_decay, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for k in params:
            g = grads[k] + (self.wd * params[k] if k.startswith("W") else 0)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= (lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(params[k].dtype)


def dead_relu_share(cache):
    """Share of hidden units that are zero for every sample in the batch."""
    return float((cache["h1"] <= 0).all(axis=0).mean())
