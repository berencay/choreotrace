"""M2: temporal CNN encoder in PyTorch (PROTOCOL.md §5).

    input (batch, 54 features, T = 96 frames)
    3 x [Conv1d k=5, padding 2 -> BatchNorm1d -> ReLU], channels 64 / 128 / 128,
    max-pool x2 after blocks 1 and 2 -> global average pool over time -> Linear 128 -> L2

Receptive field of one block-3 output: 5 -> 6 (pool) -> 14 -> 16 (pool) -> 32 frames.

Behaves exactly like M1 inside the shared loop (src/train.py): same batches, same InfoNCE,
same Adam with L2 weight decay on weights only, same schedule and checkpoint rule.
Implementation choices not fixed by the protocol (EXPERIMENTS.md, D17):
- convolutions without bias: the BatchNorm shift that follows makes a bias redundant;
- PyTorch's default initialisation;
- CPU with deterministic algorithms, so a seed reproduces a run on the same machine;
- BatchNorm in evaluation mode (running statistics) whenever embeddings are computed.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.use_deterministic_algorithms(True)


class Encoder(nn.Module):
    def __init__(self, n_features=54, channels=(64, 128, 128), kernel=5, d_out=128):
        super().__init__()
        blocks, c_in = [], n_features
        for c in channels:
            blocks.append(nn.Sequential(nn.Conv1d(c_in, c, kernel, padding=kernel // 2, bias=False),
                                        nn.BatchNorm1d(c), nn.ReLU()))
            c_in = c
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(c_in, d_out)

    def forward(self, x, return_last=False):
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.blocks) - 1:
                x = F.max_pool1d(x, 2)
        e = F.normalize(self.head(x.mean(dim=2)), dim=1)
        return (e, x) if return_last else e


def infonce(E, tau):
    """Same loss as the NumPy version: rows in pairs (0,1), (2,3), ...; softmax over the
    other rows; mean cross-entropy of the partner. Returns (loss, batch accuracy)."""
    n = E.shape[0]
    S = (E @ E.T / tau).masked_fill(torch.eye(n, dtype=torch.bool, device=E.device), float("-inf"))
    target = torch.arange(n, device=E.device) ^ 1
    return F.cross_entropy(S, target), (S.argmax(dim=1) == target).float().mean()


def param_groups(net, weight_decay):
    """L2 weight decay on convolution kernels and linear weights only, as in M1:
    biases and BatchNorm parameters (1-dimensional) get none."""
    decay = [p for p in net.parameters() if p.ndim > 1]
    no_decay = [p for p in net.parameters() if p.ndim <= 1]
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


class CNNModel:
    name = "cnn"

    def __init__(self, d_in, rng, lr, weight_decay, n_features=54, device="cpu"):
        self.T = d_in // n_features
        self.n_features = n_features
        self.device = torch.device(device)
        torch.manual_seed(int(rng.integers(2**62)))            # initialisation stream of the seed
        self.net = Encoder(n_features).to(self.device)
        self.opt = torch.optim.Adam(param_groups(self.net, weight_decay), lr=lr,
                                    betas=(0.9, 0.999), eps=1e-8)
        self.device_info = (f"{device} (PyTorch {torch.__version__}, "
                            f"{torch.get_num_threads()} threads)")

    def _tensor(self, X):
        """Rows are (T x 54) flattened frame by frame -> (batch, 54, T)."""
        x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return x.reshape(len(X), self.T, self.n_features).transpose(1, 2).contiguous().to(self.device)

    def train_step(self, X, tau, lr):
        self.net.train()
        for group in self.opt.param_groups:
            group["lr"] = lr
        loss, acc = infonce(self.net(self._tensor(X)), tau)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return loss.item(), acc.item()

    @torch.no_grad()
    def embed(self, X, batch=256):
        """Embeddings in evaluation mode; dead_relu = share of block-3 channels that are
        zero for every sequence and every position."""
        self.net.eval()
        out, active = [], None
        for i in range(0, len(X), batch):
            e, last = self.net(self._tensor(X[i:i + batch]), return_last=True)
            out.append(e.cpu().numpy())
            a = (last > 0).any(dim=2).any(dim=0)
            active = a if active is None else active | a
        self.net.train()
        return np.concatenate(out), {"dead_relu": float((~active).float().mean())}

    def get_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

    def set_state(self, state):
        self.net.load_state_dict(state)
