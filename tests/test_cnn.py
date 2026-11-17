"""M2 checks on synthetic data (PROTOCOL.md §5; EXPERIMENTS.md D17). Run: python -m tests.test_cnn"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.cnn as C
from src.mlp_numpy import Adam, backward, forward, infonce as infonce_np, init_params
from src.train import run
from tests.test_train import DATA

torch.set_default_dtype(torch.float32)


def test_output_shape_and_unit_length():
    net = C.Encoder()
    e = net(torch.randn(6, 54, 96))
    assert e.shape == (6, 128)
    assert torch.allclose(e.norm(dim=1), torch.ones(6), atol=1e-6)


def test_receptive_field_is_32_frames():
    """Linear copy of the network (no ReLU, average instead of max pooling: same windows),
    so the input gradient of one block-3 output covers exactly its receptive field."""
    net = C.Encoder().eval()
    for block in net.blocks:
        block[2] = nn.Identity()
    x = torch.zeros(1, 54, 96, requires_grad=True)
    original = C.F.max_pool1d
    C.F.max_pool1d = F.avg_pool1d
    try:
        _, last = net(x, return_last=True)
        last[0, :, 12].sum().backward()
    finally:
        C.F.max_pool1d = original
    frames = torch.nonzero(x.grad.abs().sum(dim=1)[0]).flatten()
    assert len(frames) == 32 and frames[-1] - frames[0] == 31


def test_infonce_matches_the_numpy_version():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(32, 16))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    loss_np, dE_np, acc_np = infonce_np(E, 0.1)
    Et = torch.tensor(E, requires_grad=True)
    loss_t, acc_t = C.infonce(Et, 0.1)
    loss_t.backward()
    assert abs(loss_t.item() - loss_np) < 1e-12 and acc_t.item() == acc_np
    assert np.abs(Et.grad.numpy() - dE_np).max() < 1e-12


def test_adam_with_parameter_groups_matches_the_numpy_adam():
    """A PyTorch twin of M1 trained with CNNModel's optimiser set-up must follow the NumPy
    M1 step for step: same L2 weight decay on weights only, same bias corrections and eps."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(32, 20))
    p = init_params(20, d_hidden=8, d_out=4, rng=np.random.default_rng(2), dtype=np.float64)
    twin = nn.Sequential(nn.Linear(20, 8), nn.ReLU(), nn.Linear(8, 4)).double()
    with torch.no_grad():
        twin[0].weight.copy_(torch.tensor(p["W1"].T)); twin[0].bias.copy_(torch.tensor(p["b1"]))
        twin[2].weight.copy_(torch.tensor(p["W2"].T)); twin[2].bias.copy_(torch.tensor(p["b2"]))
    opt_t = torch.optim.Adam(C.param_groups(twin, 1e-2), lr=1e-2, betas=(0.9, 0.999), eps=1e-8)
    opt_n = Adam(p, 1e-2, weight_decay=1e-2)
    Xt = torch.tensor(X)
    for _ in range(5):
        E, cache = forward(p, X)
        _, dE, _ = infonce_np(E, 0.1)
        opt_n.step(p, backward(p, cache, dE))
        loss, _ = C.infonce(F.normalize(twin(Xt), dim=1), 0.1)
        opt_t.zero_grad()
        loss.backward()
        opt_t.step()
    diff = max(np.abs(twin[0].weight.detach().numpy().T - p["W1"]).max(),
               np.abs(twin[2].bias.detach().numpy() - p["b2"]).max())
    assert diff < 1e-10, diff


def test_weight_decay_only_on_weights():
    decay, no_decay = C.param_groups(C.Encoder(), 1e-4)
    assert decay["weight_decay"] == 1e-4 and no_decay["weight_decay"] == 0.0
    assert len(decay["params"]) == 4                        # 3 conv kernels + head weight
    assert len(no_decay["params"]) == 7                     # 3 x BatchNorm (scale, shift) + head bias
    assert all(t.ndim > 1 for t in decay["params"]) and all(t.ndim == 1 for t in no_decay["params"])


def test_embeddings_do_not_depend_on_the_batch():
    """Evaluation mode uses running statistics, so a sequence's embedding is the same
    whatever else is in the batch; the model is back in training mode afterwards."""
    X = DATA.clean_inputs()[:40]
    m = C.CNNModel(X.shape[1], np.random.default_rng(0), 1e-3, 1e-4)
    for _ in range(3):
        m.train_step(X[:32], 0.1, 1e-3)
    full, _ = m.embed(X)
    part, _ = m.embed(X[:5])
    assert np.abs(full[:5] - part).max() < 1e-5
    assert m.net.training


def test_memorises_a_small_batch():
    X = DATA.inputs(np.arange(32))
    m = C.CNNModel(X.shape[1], np.random.default_rng(0), 1e-3, 1e-4)
    for _ in range(150):
        loss, acc = m.train_step(X, 0.1, 1e-3)
    assert loss < 0.05 and acc == 1.0, (loss, acc)


def test_same_seed_same_run_other_seed_differs():
    quiet = lambda *_: None
    a, _ = run(DATA, "cnn", 1e-3, 0.1, 30.0, 0, 20, eval_every=10, log=quiet)
    b, _ = run(DATA, "cnn", 1e-3, 0.1, 30.0, 0, 20, eval_every=10, log=quiet)
    c, _ = run(DATA, "cnn", 1e-3, 0.1, 30.0, 1, 20, eval_every=10, log=quiet)
    assert a["curve"] == b["curve"] and a["curve"] != c["curve"]
    assert a["device"].startswith("cpu (PyTorch")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
