"""S4D corrector for the UR5e (B4): the same job as the GRU in gru_dyn.py, with a diagonal state space model as memory.

Same network as ml_ekf's s4d.py (1-DOF), only the output is 6 joints wide:
    features (55) -> Linear -> S4D layer (H channels x N complex modes) -> GELU MLP + skip -> 6 means + 6 log vars

Two ways to run the same equations:
  * convolution mode (training): a whole chunk at once with an FFT, starting from a zero state;
  * recurrent mode (filter / live): one 10 ms step at a time, carrying the complex state z (H x N).
test_s4d() checks they agree. Train it with:

    ros2 run ml_ekf_ur5e gru_dyn --net s4d --data ~/ml_ekf_runs/ur5e_dataset --out ~/ml_ekf_runs/ur5e_s4d
"""

from __future__ import annotations

import math

import torch
from torch import nn

N_JOINTS = 6


# ************************************ #
# ************ S4D layer ************* #
# ************************************ #

class S4DLayer(nn.Module):
    """H independent diagonal SSMs (one per channel), N complex modes each. Input / output (batch, T, H)."""

    def __init__(self, H: int, N: int, dt: float) -> None:
        super().__init__()
        self.H, self.N, self.dt = H, N, dt

        # lambda_n = -exp(log_a_n) + i omega_n, S4D-Lin init: -1/2 + i pi n (same for every channel)
        self.log_a = nn.Parameter(torch.full((H, N), math.log(0.5)))
        self.omega = nn.Parameter(math.pi * torch.arange(N, dtype=torch.float32).repeat(H, 1))

        # B and C are complex; stored as real and imaginary parts (torch optimizers want real tensors)
        self.B_re = nn.Parameter(torch.ones(H, N))
        self.B_im = nn.Parameter(torch.zeros(H, N))
        self.C_re = nn.Parameter(torch.randn(H, N) * (0.5 / N) ** 0.5)
        self.C_im = nn.Parameter(torch.randn(H, N) * (0.5 / N) ** 0.5)
        self.D = nn.Parameter(torch.randn(H))  # direct feed-through (skip) term

    def discrete(self):
        """Abar, Bbar and C (complex, (H, N)) from the zero-order hold formulas."""
        lam = torch.complex(-torch.exp(self.log_a), self.omega)
        Abar = torch.exp(self.dt * lam)
        Bbar = (Abar - 1.0) / lam * torch.complex(self.B_re, self.B_im)
        C = torch.complex(self.C_re, self.C_im)
        return Abar, Bbar, C

    def kernel(self, L: int) -> torch.Tensor:
        """K[h, j] = 2 Re( sum_n C_n Abar_n^j Bbar_n ), j = 0..L-1. Shape (H, L)."""
        Abar, Bbar, C = self.discrete()
        j = torch.arange(L, device=Abar.device)
        powers = torch.exp(torch.log(Abar)[..., None] * j)  # Abar^j, (H, N, L)
        return 2.0 * torch.einsum("hn,hnl->hl", C * Bbar, powers).real

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Convolution mode over a whole sequence, starting from z = 0. u: (batch, T, H)."""
        T = u.shape[1]
        K = self.kernel(T)
        n = 2 * T  # zero padding so the FFT gives a plain (not circular) convolution
        y = torch.fft.irfft(torch.fft.rfft(u.transpose(1, 2), n=n) * torch.fft.rfft(K, n=n), n=n)[..., :T]
        return y.transpose(1, 2) + self.D * u

    def step(self, u: torch.Tensor, z: torch.Tensor | None):
        """Recurrent mode, one time step. u: (batch, H), z: (batch, H, N) complex or None (= zeros)."""
        Abar, Bbar, C = self.discrete()
        if z is None:
            z = torch.zeros(u.shape[0], self.H, self.N, dtype=Abar.dtype, device=u.device)
        z = Abar * z + Bbar * u[..., None]
        y = 2.0 * (C * z).sum(-1).real + self.D * u
        return y, z


# ************************************ #
# ************ Corrector ************* #
# ************************************ #

class S4DCorrector(nn.Module):
    """features -> (a_hat (6), log var (6)), in units of the label scale.
    Same call as GRUCorrector, so B3Filter drives it unchanged: net(x, state) -> (mu, log_var, state)."""

    def __init__(self, n_in: int, H: int = 32, N: int = 16, dt: float = 0.01) -> None:
        super().__init__()
        self.enc = nn.Linear(n_in, H)
        self.ssm = S4DLayer(H, N, dt)
        self.mix = nn.Linear(H, H)
        self.out = nn.Linear(H, 2 * N_JOINTS)
        self.H, self.N, self.dt = H, N, dt

    def head(self, u, y):
        v = torch.nn.functional.gelu(self.mix(torch.nn.functional.gelu(y))) + u
        o = self.out(v)
        return o[..., :N_JOINTS], o[..., N_JOINTS:].clamp(-8, 6)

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
    net = S4DCorrector(55).double()
    x = torch.randn(2, 300, 55, dtype=torch.float64)
    mu_conv, _, _ = net(x)
    z, mus = None, []
    for k in range(x.shape[1]):
        mu, _, z = net(x[:, k:k + 1], z)
        mus.append(mu)
    err = (torch.cat(mus, 1) - mu_conv).abs().max().item()
    print(f"[s4d] conv vs step max difference {err:.2e}")
    assert err < 1e-8, err


if __name__ == "__main__":
    test_s4d()
