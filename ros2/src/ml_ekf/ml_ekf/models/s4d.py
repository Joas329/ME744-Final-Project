# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Joaquin Philco <joaquinphilco@hotmail.com>

import math
import torch

from torch import nn
from pathlib import Path
# Shared parts live in model_abstract.py. They are re-exported here so older imports (from .s4d import ...) keep working.
from .model_abstract import (FEATURES, load, label, features_from_b1aug, train_net, run_b3, run_b1aug, run_b1, score,
                             common_args, run_pipeline)
from .gru import GRUCorrector

# B4 = B3 with the GRU swapped for an S4D (a diagonal state space model).
# Data, features, labels, training loop, the filter (run_b3), the scores and the pipeline all come from model_abstract.py,
# so B3 and B4 are compared on exactly the same footing.

# ******************************************* #
# **************** S4D layer **************** #
# ******************************************* #
class S4DLayer(nn.Module):
    """H independent diagonal SSMs (one per channel), N complex modes each. Input / output (batch, T, H).

    Each mode n is a tiny linear system: z_n[k+1] = Abar_n z_n[k] + Bbar_n u[k], and the channel output is
    y[k] = 2 Re( sum_n C_n z_n[k] ) + D u[k]. Abar_n = exp(dt lambda_n) decides how long the mode remembers.
    """

    def __init__(self, H: int, N: int, dt: float) -> None:
        super().__init__()
        self.H = H # channels
        self.N = N # complex modes per channel
        self.dt = dt # filter step [s], the SSM is discretised with it

        # lambda_n = -exp(log_a_n) + i omega_n, S4D-Lin init: -1/2 + i pi n (same for every channel)
        self.log_a = nn.Parameter(torch.full((H, N), math.log(0.5))) # decay rate (log, so it stays positive)
        self.omega = nn.Parameter(math.pi * torch.arange(N, dtype=torch.float32).repeat(H, 1)) # oscillation frequency [rad/s]

        # B and C are complex; stored as real and imaginary parts (torch optimizers want real tensors)
        self.B_re = nn.Parameter(torch.ones(H, N))
        self.B_im = nn.Parameter(torch.zeros(H, N))
        self.C_re = nn.Parameter(torch.randn(H, N) * (0.5 / N) ** 0.5)
        self.C_im = nn.Parameter(torch.randn(H, N) * (0.5 / N) ** 0.5)
        self.D = nn.Parameter(torch.randn(H)) # direct feed-through (skip) term

    def discrete(self):
        """Abar, Bbar and C (all complex, (H, N)) from the zero-order hold formulas."""
        lam = torch.complex(-torch.exp(self.log_a), self.omega) # continuous-time pole
        Abar = torch.exp(self.dt * lam) # discrete pole: how much of z survives one step
        Bbar = (Abar - 1.0) / lam * torch.complex(self.B_re, self.B_im) # zero-order hold input matrix
        C = torch.complex(self.C_re, self.C_im)
        return Abar, Bbar, C

    def kernel(self, L: int) -> torch.Tensor:
        """K[h, j] = 2 Re( sum_n C_n Abar_n^j Bbar_n ), j = 0..L-1. Shape (H, L). The impulse response of each channel."""
        Abar, Bbar, C = self.discrete()
        j = torch.arange(L, device=Abar.device)
        powers = torch.exp(torch.log(Abar)[..., None] * j) # Abar^j, (H, N, L)
        return 2.0 * torch.einsum("hn,hnl->hl", C * Bbar, powers).real

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Convolution mode over a whole sequence, starting from z = 0. u: (batch, T, H). Used for training (fast)."""
        T = u.shape[1]
        K = self.kernel(T)
        n = 2 * T # zero padding so the FFT gives a plain (not circular) convolution
        y = torch.fft.irfft(torch.fft.rfft(u.transpose(1, 2), n=n) * torch.fft.rfft(K, n=n), n=n)[..., :T]
        return y.transpose(1, 2) + self.D * u

    def step(self, u: torch.Tensor, z: torch.Tensor | None):
        """Recurrent mode, one time step. u: (batch, H), z: (batch, H, N) complex or None (= zeros). Used in the filter."""
        Abar, Bbar, C = self.discrete()

        if z is None:
            z = torch.zeros(u.shape[0], self.H, self.N, dtype=Abar.dtype, device=u.device)

        z = Abar * z + Bbar * u[..., None] # every mode decays / rotates, then takes in the new input
        y = 2.0 * (C * z).sum(-1).real + self.D * u # read out the channel
        return y, z

# ************************************************ #
# **************** Network S4D ******************* #
# ************************************************ #
class S4DCorrector(nn.Module):
    """features -> (a_hat, log var_a), both in units of the label scale. Same outputs as GRUCorrector,
    so run_b3() from gru.py can drive it unchanged: net(x, state) -> (mu, log_var, state)."""

    def __init__(self, n_in: int, H: int = 32, N: int = 16, dt: float = 0.01) -> None:
        super().__init__()
        self.enc = nn.Linear(n_in, H) # features -> H channels
        self.ssm = S4DLayer(H, N, dt) # the memory
        self.mix = nn.Linear(H, H) # mixes the channels
        self.out = nn.Linear(H, 2) # -> (mean, log variance)
        self.H = H
        self.N = N
        self.dt = dt

    def head(self, u, y):
        v = torch.nn.functional.gelu(self.mix(torch.nn.functional.gelu(y))) + u # residual: the input u is added back
        output = self.out(v)
        return output[..., 0], output[..., 1].clamp(-8, 6)

    def forward(self, x, z=None):
        """x: (batch, T, n_in). With no state and T > 1: convolution mode (training).
        Otherwise: recurrent mode, step by step, carrying the state z (filter / live use)."""
        u = self.enc(x)

        if z is None and x.shape[1] > 1:
            y = self.ssm(u)
            mu, lv = self.head(u, y)
            return mu, lv, None

        ys = []
        for k in range(x.shape[1]):
            y, z = self.ssm.step(u[:, k], z)
            ys.append(y)

        mu, lv = self.head(u, torch.stack(ys, 1))
        return mu, lv, z

def test_s4d() -> None:
    """Convolution and recurrent modes must give the same output (they are the same equation)."""
    torch.manual_seed(0)
    net = S4DCorrector(len(FEATURES)).double()
    x = torch.randn(2, 300, len(FEATURES), dtype=torch.float64)

    mu_conv, lv_conv, _ = net(x) # whole sequence at once

    z = None
    mus = []
    for k in range(x.shape[1]): # one step at a time
        mu, lv, z = net(x[:, k:k + 1], z)
        mus.append(mu)

    err = (torch.cat(mus, 1) - mu_conv).abs().max().item()
    print(f"[s4d] conv vs step max difference {err:.2e}")
    assert err < 1e-8, err

# ************************************** #
# ************** Training ************** #
# ************************************** #
def make_s4d_optimizer(net, lr: float):
    # The S4D paper trains lambda (log_a, omega) with a smaller learning rate than the rest, it keeps the memory stable
    ssm_A = [net.ssm.log_a, net.ssm.omega]

    others = []
    for name, p in net.named_parameters():
        if name not in ("ssm.log_a", "ssm.omega"):
            others.append(p)

    return torch.optim.Adam([{"params": others, "lr": lr}, {"params": ssm_A, "lr": min(lr, 1e-3)}]) # Optimizer Adam, two learning rates

def train_s4d(X_train, y_train, X_val, y_val, epochs: int, chunk: int, H: int, N: int, dt: float, lr: float, device, seed: int, log=print):
    # Kept for older scripts: build an S4D and train it with the shared loop.
    torch.manual_seed(seed)
    net = S4DCorrector(X_train[0].shape[1], H, N, dt)
    return train_net(net, lambda n: make_s4d_optimizer(n, lr), X_train, y_train, X_val, y_val, epochs, chunk, device, seed, log)

def load_s4d(path):
    # Load a trained s4d.pt (pruning, fast filter, live estimator). Returns (net, norm, checkpoint).
    ck = torch.load(Path(path).expanduser(), weights_only=False)

    net = S4DCorrector(len(ck["features"]), ck["H"], ck["N"], ck["dt"])
    net.load_state_dict(ck["state_dict"])

    norm = {"mu": ck["mu"], "sd": ck["sd"], "y_scale": ck["y_scale"]}
    return net.eval(), norm, ck

# *************** #
# ****  main **** #
# *************** #
def main() -> None:
    ap = common_args("Train and score B4 (S4D dynamics correction on B1-aug).", out="~/ml_ekf_runs/s4d_dyn", lr=3e-3)
    ap.add_argument("--H", type=int, default=32, help="channels")
    ap.add_argument("--N", type=int, default=16, help="complex modes per channel")
    ap.add_argument("--gru", default="", help="trained gru.pt, to put B3 in the same table (optional)")
    a = ap.parse_args()

    test_s4d() # sanity check before anything else

    R = a.sigma**2

    # Optional: the trained GRU in the same table
    extra_filters = []
    if a.gru:
        ck = torch.load(Path(a.gru).expanduser(), weights_only=False)

        gru = GRUCorrector(len(ck["features"]), ck["hidden"])
        gru.load_state_dict(ck["state_dict"])
        gru.eval()

        gru_norm = {"mu": ck["mu"], "sd": ck["sd"], "y_scale": ck["y_scale"]}
        extra_filters.append(("B3 GRU", lambda d: run_b3(d, gru, gru_norm, ck["q_b3"], R)))

        print(f"[b4] B3 from {a.gru}: {sum(p.numel() for p in gru.parameters())} parameters, q_d {ck['q_b3'][2]:.3g}")

    def build_net(n_in, dt):
        return S4DCorrector(n_in, a.H, a.N, dt)

    def make_optimizer(net):
        return make_s4d_optimizer(net, a.lr)

    def after_training(net):
        # What the S4D learned about memory: how long each mode remembers (time for |Abar|^k to fall to 1/e)
        with torch.no_grad():
            decay = torch.exp(net.ssm.log_a).flatten()

        print(f"[b4] mode memory 1/Re(lambda): median {1 / decay.median():.2f} s, range {1 / decay.max():.2f} - {1 / decay.min():.2f} s", flush=True)

    run_pipeline(a, tag="b4", name="B4 S4D", build_net=build_net, make_optimizer=make_optimizer,
                 checkpoint_file="s4d.pt", q_key="q_b4", extra_ckpt={"H": a.H, "N": a.N},
                 extra_filters=extra_filters, after_training=after_training)

if __name__ == "__main__":
    main()
