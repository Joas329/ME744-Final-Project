# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Joaquin Philco <joaquinphilco@hotmail.com>

import csv
import json
import math
import time
import torch
import argparse
import numpy as np

from torch import nn
from pathlib import Path
from ..ekf import ServoArmModel
from .model_abstract import load_splits, label, features_from_b1aug, run_b3, run_b1aug, score
from .s4d import S4DCorrector, load_s4d

try:
    from numba import njit # compiles the filter step to machine code
    HAVE_NUMBA = True
except Exception: # (missing or broken numba) still runs (same numbers), just slowly: pip install --user numba coverage
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

# ***************************************** #
# **************** Pruning **************** #
# ***************************************** #
@torch.no_grad()
def resonance_scores(net: S4DCorrector, u: torch.Tensor) -> torch.Tensor:
    """Resonance index per mode, (H, N). u: the S4D input sequences (B, T, H) from calibration data (val, no labels).

    R_hn = |C_hn|^2 * mean_j [ |Bbar_hn|^2 S_u,h(nu_j) / |e^{i nu_j} - Abar_hn|^2 ]
    S_u,h is the power spectrum of what channel h actually receives, and 1 / |e^{i nu} - Abar|^2 is how strongly
    mode n resonates at frequency nu. So R is "how much of the channel output this mode makes, for the inputs it really sees".
    """
    Abar, Bbar, C = net.ssm.discrete()
    Abar = Abar.to(torch.complex128)
    Bbar = Bbar.to(torch.complex128)
    C = C.to(torch.complex128)

    u = u.double()
    L = u.shape[1]

    U = torch.fft.fft(u.transpose(1, 2), dim=-1) # (B, H, L)
    S_u = (U.abs() ** 2).mean(0) / L # input power spectrum of each channel, averaged over runs: (H, L)
    nu = 2 * math.pi * torch.arange(L, dtype=torch.float64) / L # frequencies [rad / step]

    r = Abar.abs().clamp(max=1 - 1 / L) # cap the pole radius, so a very slow mode does not get an infinite score
    pole = r * torch.exp(1j * torch.angle(Abar))
    resp = 1.0 / (torch.exp(1j * nu)[None, None, :] - pole[..., None]).abs() ** 2 # how much each mode amplifies each frequency, (H, N, L)

    return (C.abs() ** 2) * (Bbar.abs() ** 2) * (S_u[:, None, :] * resp).mean(-1)

def keep_indices(score_hn: torch.Tensor, n_keep: int) -> torch.Tensor:
    # Every channel keeps its n_keep highest-scoring modes. (H, n_keep) indices, sorted.
    return torch.sort(torch.topk(score_hn, n_keep, dim=1).indices, dim=1).values

@torch.no_grad()
def bank_nll(net: S4DCorrector, removed, Xv: torch.Tensor, yv: torch.Tensor) -> float:
    # Val NLL of the corrector with some banks switched off. A bank = mode slot n in every channel (S4D-Lin starts slot n
    # at the same frequency pi n in all channels, so a slot is one "frequency band" of the memory).
    # Switching a bank off = setting its C to 0, so it adds nothing to the output (same as removing it).
    C_re = net.ssm.C_re.clone()
    C_im = net.ssm.C_im.clone()

    for n in removed:
        net.ssm.C_re[:, n] = 0.0
        net.ssm.C_im[:, n] = 0.0

    mu, lv, _ = net(Xv) # convolution mode over the val chunks
    m = torch.isfinite(yv)
    nll = (0.5 * ((torch.nan_to_num(yv) - mu) ** 2 * torch.exp(-lv) + lv))[m].mean().item()

    net.ssm.C_re.copy_(C_re) # put the bank back
    net.ssm.C_im.copy_(C_im)
    return nll

@torch.no_grad()
def greedy_bank_order(net: S4DCorrector, Xv: torch.Tensor, yv: torch.Tensor, log=print):
    """Prune banks one at a time: each round, try removing every remaining bank, and remove the one whose removal
    hurts the val NLL least. Returns the banks in pruning order (first pruned -> last kept) and the val NLL after each step.
    The banks pruned last are the ones the model needs most (measured, not estimated)."""
    remaining = list(range(net.N))
    removed = []
    order, nll_after = [], []

    log(f"[b5] greedy bank pruning: full model val NLL {bank_nll(net, removed, Xv, yv):.3f}")

    while len(remaining) > 1:
        trial = []
        for n in remaining:
            trial.append(bank_nll(net, removed + [n], Xv, yv))

        best = int(np.argmin(trial)) # the bank we miss least
        n = remaining.pop(best)
        removed.append(n)
        order.append(n)
        nll_after.append(trial[best])

        log(f"  pruned bank {n:2d}: val NLL {trial[best]:.3f}  ({len(remaining)} left)")

    order.append(remaining[0]) # the last bank standing
    nll_after.append(float("nan"))
    return order, nll_after

def bank_keep(order, H: int, n_keep: int) -> torch.Tensor:
    # Keep the last n_keep banks of the greedy order (the same slots in every channel). (H, n_keep) indices, sorted.
    kept = sorted(order[-n_keep:])
    return torch.tensor(kept).repeat(H, 1)

@torch.no_grad()
def compact(net: S4DCorrector, keep: torch.Tensor) -> S4DCorrector:
    # A new, smaller S4DCorrector with only the kept modes (a real smaller model, not a mask). Everything else is copied as is.
    new = S4DCorrector(net.enc.in_features, net.H, keep.shape[1], net.dt)

    new.enc.load_state_dict(net.enc.state_dict())
    new.mix.load_state_dict(net.mix.state_dict())
    new.out.load_state_dict(net.out.state_dict())
    new.ssm.D.copy_(net.ssm.D)

    for name in ("log_a", "omega", "B_re", "B_im", "C_re", "C_im"): # the per-mode parameters
        getattr(new.ssm, name).copy_(torch.gather(getattr(net.ssm, name), 1, keep))

    return new.eval()

def finetune(net: S4DCorrector, Xs, ys, epochs: int, chunk: int = 200, lr: float = 1e-3, seed: int = 0):
    # A few epochs of the same NLL training as s4d.py, starting from the pruned weights.
    if epochs <= 0:
        return net

    torch.manual_seed(seed)

    xs, yy = [], []
    for X, y in zip(Xs, ys): # cut every run into chunk-long pieces (NaN labels masked)
        for i in range(0, len(X) - chunk + 1, chunk // 2):
            xs.append(X[i:i + chunk])
            yy.append(y[i:i + chunk])

    Xc = torch.tensor(np.stack(xs))
    yc = torch.tensor(np.stack(yy))

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)

    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Xc), generator=g)

        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            mu, lv, _ = net(Xc[b])
            m = torch.isfinite(yc[b])
            loss = (0.5 * ((torch.nan_to_num(yc[b]) - mu) ** 2 * torch.exp(-lv) + lv))[m].mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

    return net.eval()

# ************************************** #
# ********* Compiled filter step ******* #
# ************************************** #


@njit(cache=True, fastmath=False)
def _deriv(th, om, d, r, aex, J, bb, mgl, kp, kd):
    """f(x, r) of B1-aug plus the corrector's extra acceleration (B3Model.f)."""
    return om, (kp * (r - th) - (kd + bb) * om - mgl * math.sin(th)) / J + d + aex


@njit(cache=True)
def _jac(th, J, bb, mgl, kp, kd, A):
    """Continuous Jacobian of AugServoArmModel (the extra acceleration is a constant, so it adds nothing)."""
    A[:] = 0.0
    A[0, 1] = 1.0
    A[1, 0] = -(kp + mgl * math.cos(th)) / J
    A[1, 1] = -(kd + bb) / J
    A[1, 2] = 1.0


@njit(cache=True)
def _mm(X, Y, out):
    for i in range(3):
        for j in range(3):
            s = 0.0
            for k in range(3):
                s += X[i, k] * Y[k, j]
            out[i, j] = s


@njit(cache=True)
def _predict(x, P, r_sub, dt, aex, Q, phys, work):
    """EKF predict over one filter step: len(r_sub) RK4 sub-steps with their exact Jacobian (= ekf.py)."""
    J, bb, mgl, kp, kd = phys[0], phys[1], phys[2], phys[3], phys[4]
    F, Fj, A, D, T1, T2 = work[0], work[1], work[2], work[3], work[4], work[5]
    h = dt / r_sub.shape[0]
    F[:] = 0.0
    for i in range(3):
        F[i, i] = 1.0
    th, om, d = x[0], x[1], x[2]
    for j in range(r_sub.shape[0]):
        r = r_sub[j]
        # stage 1
        k1a, k1b = _deriv(th, om, d, r, aex, J, bb, mgl, kp, kd)
        _jac(th, J, bb, mgl, kp, kd, A)
        for a in range(3):
            for b in range(3):
                Fj[a, b] = A[a, b]          # Fj accumulates d1 + 2 d2 + 2 d3 + d4
                D[a, b] = (1.0 if a == b else 0.0) + 0.5 * h * A[a, b]
        # stage 2
        th2, om2 = th + 0.5 * h * k1a, om + 0.5 * h * k1b
        k2a, k2b = _deriv(th2, om2, d, r, aex, J, bb, mgl, kp, kd)
        _jac(th2, J, bb, mgl, kp, kd, A)
        _mm(A, D, T1)  # d2
        for a in range(3):
            for b in range(3):
                Fj[a, b] += 2.0 * T1[a, b]
                D[a, b] = (1.0 if a == b else 0.0) + 0.5 * h * T1[a, b]
        # stage 3
        th3, om3 = th + 0.5 * h * k2a, om + 0.5 * h * k2b
        k3a, k3b = _deriv(th3, om3, d, r, aex, J, bb, mgl, kp, kd)
        _jac(th3, J, bb, mgl, kp, kd, A)
        _mm(A, D, T1)  # d3
        for a in range(3):
            for b in range(3):
                Fj[a, b] += 2.0 * T1[a, b]
                D[a, b] = (1.0 if a == b else 0.0) + h * T1[a, b]
        # stage 4
        th4, om4 = th + h * k3a, om + h * k3b
        k4a, k4b = _deriv(th4, om4, d, r, aex, J, bb, mgl, kp, kd)
        _jac(th4, J, bb, mgl, kp, kd, A)
        _mm(A, D, T1)  # d4
        for a in range(3):
            for b in range(3):
                Fj[a, b] = (1.0 if a == b else 0.0) + h / 6.0 * (Fj[a, b] + T1[a, b])
        th = th + h / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
        om = om + h / 6.0 * (k1b + 2 * k2b + 2 * k3b + k4b)
        _mm(Fj, F, T2)
        F[:] = T2
    x[0], x[1], x[2] = th, om, d
    _mm(F, P, T1)
    for a in range(3):
        for b in range(3):
            s = 0.0
            for k in range(3):
                s += T1[a, k] * F[b, k]
            T2[a, b] = s + Q[a, b]
    P[:] = T2


@njit(cache=True)
def _update(x, P, zm, R):
    """Scalar position update, Joseph form (= EKF.update). Returns innovation and its variance."""
    y = zm - x[0]
    S = P[0, 0] + R
    K0, K1, K2 = P[0, 0] / S, P[1, 0] / S, P[2, 0] / S
    x[0] += K0 * y
    x[1] += K1 * y
    x[2] += K2 * y
    # IKH = I - K e0^T ; P = IKH P IKH^T + R K K^T
    K = (K0, K1, K2)
    M = np.empty((3, 3))
    for a in range(3):
        for b in range(3):
            M[a, b] = P[a, b] - K[a] * P[0, b]
    for a in range(3):
        for b in range(3):
            P[a, b] = M[a, b] - M[a, 0] * K[b] + R * K[a] * K[b]
    return y, S


@njit(cache=True)
def _gelu(v):
    return 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))  # exact GELU, same as torch's default


@njit(cache=True)
def _corrector(phi, net, zre, zim, u, yb):
    """S4D corrector, one recurrent step. phi: normalised features. Updates the mode state in place.
    net = (We, be, Are, Aim, Bre, Bim, Cre, Cim, D, Wm, bm, Wo, bo). Returns (mu, log_var) in label units."""
    We, be, Are, Aim, Bre, Bim, Cre, Cim, Dd, Wm, bm, Wo, bo = net
    H, N = Are.shape
    F = We.shape[1]
    for h in range(H):
        s = be[h]
        for f in range(F):
            s += We[h, f] * phi[f]
        u[h] = s
    # the part pruning shrinks: H x N complex modes
    for h in range(H):
        uh = u[h]
        acc = 0.0
        for n in range(N):
            ar, ai, zr, zi = Are[h, n], Aim[h, n], zre[h, n], zim[h, n]
            nr = ar * zr - ai * zi + Bre[h, n] * uh
            ni = ar * zi + ai * zr + Bim[h, n] * uh
            zre[h, n], zim[h, n] = nr, ni
            acc += Cre[h, n] * nr - Cim[h, n] * ni
        yb[h] = _gelu(2.0 * acc + Dd[h] * uh)
    mu, lv = bo[0], bo[1]
    for h in range(H):
        s = bm[h]
        for g in range(H):
            s += Wm[h, g] * yb[g]
        v = _gelu(s) + u[h]
        mu += Wo[0, h] * v
        lv += Wo[1, h] * v
    return mu, min(max(lv, -8.0), 6.0)


@njit(cache=True)
def _features(x, P, r_last, r_prev, innov, since, mu_x, sd_x, phi):
    """gru.feature_row, normalised: (row - mu) / sd."""
    phi[0] = math.sin(x[0])
    phi[1] = math.cos(x[0])
    phi[2] = x[1]
    phi[3] = x[2]
    phi[4] = r_last - x[0]
    phi[5] = r_last - r_prev
    phi[6] = innov
    phi[7] = math.log1p(since)
    phi[8] = 0.5 * math.log(P[1, 1])
    phi[9] = 0.5 * math.log(P[2, 2])
    for i in range(10):
        phi[i] = (phi[i] - mu_x[i]) / sd_x[i]


@njit(cache=True)
def _step(x, P, zre, zim, r_sub, r_prev, innov, since, zm, use_net, net, mu_x, sd_x, y_scale, dt, Q, R, phys,
          work, phi, u, yb):
    """One full B4 filter step k-1 -> k (exactly the body of gru.run_b3). Returns (innov, since)."""
    aex, var_a = 0.0, 0.0
    if use_net:
        _features(x, P, r_sub[r_sub.shape[0] - 1], r_prev, innov, since, mu_x, sd_x, phi)
        mu, lv = _corrector(phi, net, zre, zim, u, yb)
        aex = mu * y_scale
        var_a = math.exp(lv) * y_scale * y_scale
    _predict(x, P, r_sub, dt, aex, Q, phys, work)
    if use_net:
        g0, g1 = 0.5 * dt * dt, dt  # G = [dt^2/2, dt, 0]: the corrector's own uncertainty enters like a push
        P[0, 0] += var_a * g0 * g0
        P[0, 1] += var_a * g0 * g1
        P[1, 0] += var_a * g0 * g1
        P[1, 1] += var_a * g1 * g1
    if not math.isnan(zm):
        y, S = _update(x, P, zm, R)
        return y / math.sqrt(S), 0
    return innov, since + 1


@njit(cache=True)
def _run(z, r_sub, x, P, zre, zim, use_net, net, mu_x, sd_x, y_scale, dt, Q, R, phys, work, phi, u, yb, xs, Ps):
    """A whole recording in one compiled call (gru.run_b3)."""
    T = z.shape[0]
    innov, since = 0.0, 0
    if not math.isnan(z[0]):
        _update(x, P, z[0], R)
    xs[0] = x
    Ps[0] = P
    for k in range(1, T):
        r_prev = r_sub[k - 2, r_sub.shape[1] - 1] if k > 1 else r_sub[0, 0]
        innov, since = _step(x, P, zre, zim, r_sub[k - 1], r_prev, innov, since, z[k], use_net, net, mu_x, sd_x,
                             y_scale, dt, Q, R, phys, work, phi, u, yb)
        xs[k] = x
        Ps[k] = P


@njit(cache=True)
def _ssm_only(U, Are, Aim, Bre, Bim, Cre, Cim, zre, zim):
    """Only the H x N mode update over a sequence of S4D inputs U (T, H): the exact part that pruning removes."""
    H, N = Are.shape
    s = 0.0
    for k in range(U.shape[0]):
        for h in range(H):
            uh = U[k, h]
            acc = 0.0
            for n in range(N):
                ar, ai, zr, zi = Are[h, n], Aim[h, n], zre[h, n], zim[h, n]
                nr = ar * zr - ai * zi + Bre[h, n] * uh
                ni = ar * zi + ai * zr + Bim[h, n] * uh
                zre[h, n], zim[h, n] = nr, ni
                acc += Cre[h, n] * nr - Cim[h, n] * ni
            s += acc
    return s


@njit(cache=True)
def _net_only(Phi, net, zre, zim, u, yb):
    """Only the corrector over a sequence of (already normalised) feature rows: the part that pruning shrinks."""
    s = 0.0
    for k in range(Phi.shape[0]):
        mu, lv = _corrector(Phi[k], net, zre, zim, u, yb)
        s += mu
    return s

# ************************************** #
# ************ Python side ************* #
# ************************************** #
def net_arrays(net):
    """Plain float64 arrays from a trained S4DCorrector (torch), in the order _corrector expects."""

    with torch.no_grad():
        Abar, Bbar, C = net.ssm.discrete()
        g = lambda t: np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float64))
        Abar, Bbar, C = Abar.to(torch.complex128), Bbar.to(torch.complex128), C.to(torch.complex128)
        return (g(net.enc.weight), g(net.enc.bias), g(Abar.real), g(Abar.imag), g(Bbar.real), g(Bbar.imag),
                g(C.real), g(C.imag), g(net.ssm.D), g(net.mix.weight), g(net.mix.bias), g(net.out.weight), g(net.out.bias))


class FastB4:
    """B4 / B5 filter (EKF + S4D corrector), compiled. Same interface as ekf.EKF for the live node:
    predict(r_sub) once per dt, update(z) when a measurement exists, .x and .P.
    use_net=False turns the corrector off (then it is plain B1-aug)."""

    def __init__(self, net, norm, q, R, dt=0.01, x0=(0.0, 0.0, 0.0), use_net=True, phys=None):

        m = ServoArmModel() if phys is None else phys
        self.phys = np.array([m.J, m.b, m.mgl, m.kp, m.kd], float)
        self.net = net_arrays(net) if not isinstance(net, tuple) else net
        H, N = self.net[2].shape
        self.H, self.N = H, N
        self.mu_x = np.asarray(norm["mu"], np.float64)
        self.sd_x = np.asarray(norm["sd"], np.float64)
        self.y_scale = float(norm["y_scale"])
        self.dt, self.R, self.use_net = float(dt), float(R), bool(use_net)
        self.Q = np.diag(np.asarray(q, float)) * dt
        self.work = np.zeros((6, 3, 3))
        self.phi, self.u, self.yb = np.zeros(10), np.zeros(H), np.zeros(H)
        self.reset(x0)

    def reset(self, x0):
        self.x = np.asarray(x0, float).copy()
        self.P = np.diag([0.1 ** 2, 1.0 ** 2, 50.0 ** 2])
        self.zre, self.zim = np.zeros((self.H, self.N)), np.zeros((self.H, self.N))
        self.innov, self.since, self.r_prev, self._r = 0.0, 0, None, None
        self._z = np.nan

    # live use: predict then (maybe) update, like ekf.EKF
    def predict(self, r_sub):
        r_sub = np.asarray(r_sub, float)
        r_prev = r_sub[0] if self.r_prev is None else self.r_prev
        self._r = (r_sub, r_prev)
        self._pending = True

    def update(self, z):
        self._z = float(z)
        self._flush()

    def _flush(self):
        r_sub, r_prev = self._r
        self.innov, self.since = _step(self.x, self.P, self.zre, self.zim, r_sub, r_prev, self.innov, self.since,
                                       self._z, self.use_net, self.net, self.mu_x, self.sd_x, self.y_scale, self.dt,
                                       self.Q, self.R, self.phys, self.work, self.phi, self.u, self.yb)
        self.r_prev = r_sub[-1]
        self._z = np.nan
        self._pending = False

    def step(self, r_sub, z=np.nan):
        """predict + update in one call (z = NaN: no measurement this step)."""
        self.predict(r_sub)
        self._z = float(z)
        self._flush()

    def run(self, d):
        """Whole recording (offline). Same output as gru.run_b3: xs (T, 3), Ps (T, 3, 3)."""
        z0 = d["z"][np.isfinite(d["z"])][0]
        self.reset((z0, 0.0, 0.0))
        T = len(d["t"])
        xs, Ps = np.zeros((T, 3)), np.zeros((T, 3, 3))
        _run(np.ascontiguousarray(d["z"], dtype=np.float64), np.ascontiguousarray(d["r_sub"], dtype=np.float64),
             self.x, self.P, self.zre, self.zim, self.use_net, self.net, self.mu_x, self.sd_x, self.y_scale,
             float(d["dt"]), self.Q, self.R, self.phys, self.work, self.phi, self.u, self.yb, xs, Ps)
        return xs, Ps

class LiveB4:
    """Wrapper for estimator.py: predict() is called every step and update() only when a reading arrived,
    while the compiled step wants both at once. So predict() only stores the targets, and the step runs
    at the next predict() (no reading came) or at update() (a reading came). .x / .P are therefore one
    call behind right after predict(); the node publishes after update() or the next predict(), so it
    always publishes the finished step."""

    def __init__(self, fast: FastB4):
        self.f = fast

    @property
    def x(self):
        return self.f.x

    @property
    def P(self):
        return self.f.P

    def predict(self, r_sub):
        if getattr(self.f, "_pending", False):
            self.f._flush()  # previous step had no reading
        self.f.predict(r_sub)

    def update(self, z):
        self.f.update(z)

    def finish(self):
        if getattr(self.f, "_pending", False):
            self.f._flush()

def load_fast(path, x0=(0.0, 0.0, 0.0)):
    """FastB4 from an s4d.pt / s4d_N<n>.pt checkpoint (q and sigma come from the checkpoint)."""

    net, norm, ck = load_s4d(path)
    return FastB4(net, norm, ck["q_b4"], ck["sigma"] ** 2, ck["dt"], x0=x0), ck

def warmup():
    """Compile once (a few seconds the first time, cached afterwards in __pycache__)."""
    H, N = 2, 1
    net = (np.zeros((H, 10)), np.zeros(H), np.full((H, N), 0.9), np.zeros((H, N)), np.ones((H, N)), np.zeros((H, N)),
           np.ones((H, N)), np.zeros((H, N)), np.zeros(H), np.zeros((H, H)), np.zeros(H), np.zeros((2, H)), np.zeros(2))
    f = FastB4(net, {"mu": np.zeros(10), "sd": np.ones(10), "y_scale": 1.0}, [0.0, 1.0, 1.0], 1e-4)
    d = {"t": np.zeros(5), "z": np.array([0.1, np.nan, 0.1, np.nan, 0.1]), "r_sub": np.zeros((5, 10)), "dt": 0.01}
    f.run(d)
    f.step(np.zeros(10), 0.1)
    _net_only(np.zeros((3, 10)), net, f.zre, f.zim, f.u, f.yb)
    _ssm_only(np.zeros((3, H)), *net[2:8], f.zre, f.zim)

# **************************************** #
# **************** Timing **************** #
# **************************************** #
def per_step_us(fn, T, reps):
    # Time of one step in microseconds: best of reps whole-run timings (the one least disturbed by other programs), / T steps.
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e6 * float(np.min(ts)) / T

def time_model(f: FastB4, net, d: dict, norm: dict, q, R: float, Phi: np.ndarray, reps: int) -> dict:
    # All timings of one model. f: its compiled filter, net: the same model in torch, d: the run used for timing.
    T = len(d["t"])
    tm = {}

    # old way: run_b3 with the torch net, Python loop (one run is enough, it is slow)
    t0 = time.perf_counter()
    run_b3(d, net, norm, q, R)
    tm["torch_us"] = 1e6 * (time.perf_counter() - t0) / T

    # compiled filter, whole run in one call
    tm["fast_us"] = per_step_us(lambda: f.run(d), T, reps)

    # only the compiled S4D corrector, and only its mode update
    zre = np.zeros((f.H, f.N))
    zim = np.zeros((f.H, f.N))
    tm["net_us"] = per_step_us(lambda: _net_only(Phi, f.net, zre, zim, f.u, f.yb), len(Phi), reps)

    U = np.ascontiguousarray(Phi @ f.net[0].T + f.net[1]) # what the modes receive
    tm["ssm_us"] = per_step_us(lambda: _ssm_only(U, *f.net[2:8], zre, zim), len(U), reps)

    # live: one Python call per step, like the ROS node
    def live_run():
        f.reset((0.0, 0.0, 0.0))
        for k in range(1, T):
            f.step(d["r_sub"][k - 1], d["z"][k])

    tm["live_us"] = per_step_us(live_run, T - 1, max(3, reps // 4))
    return tm

def model_size(net, path: Path) -> dict:
    # How big a model is: parameters, the memory the filter carries between steps, multiply-adds per step, file on disk.
    params = sum(p.numel() for p in net.parameters())
    return {"params": params,
            "weights_kb": params * 4 / 1024, # float32 weights in memory
            "state_floats": 2 * net.H * net.N, # S4D memory carried step to step: H x N complex numbers = 2 H N floats
            "macs": 8 * net.H * net.N + 10 * net.H + net.H * net.H + 2 * net.H, # multiply-adds per corrector step
            "file_kb": path.stat().st_size / 1024} # saved .pt file

def flat(acc: dict) -> dict:
    out = {}
    for s, m in acc.items():
        for k, v in m.items():
            out[f"{s}_{k}"] = v
    return out

# *************** #
# ****  main **** #
# *************** #
def main() -> None:
    ap = argparse.ArgumentParser(description="B5: prune B4's S4D modes with the resonance index; score and time each size (compiled filter).")
    ap.add_argument("--model", default="~/ml_ekf_runs/s4d_dyn/s4d.pt", help="trained s4d.pt from ros2 run ml_ekf s4d")
    ap.add_argument("--data", default="~/ml_ekf_runs/dataset")
    ap.add_argument("--out", default="~/ml_ekf_runs/s4d_prune")
    ap.add_argument("--keep", default="16,8,4,2,1", help="modes kept per channel")
    ap.add_argument("--finetune", type=int, default=5, help="fine-tune epochs after pruning (0 = none)")
    ap.add_argument("--method", default="greedy", help="greedy (bank-by-bank on measured val loss), resonance (index), or both: greedy,resonance")
    ap.add_argument("--random", action="store_true", help="also prune with a random score (is the method better than chance?)")
    ap.add_argument("--reps", type=int, default=100, help="repetitions for the compiled timings")
    ap.add_argument("--skip", type=float, default=1.0, help="seconds left out of the scores at the start")
    a = ap.parse_args()

    torch.set_num_threads(1) # batch 1, one thread: like the live estimator

    if not HAVE_NUMBA:
        print("[b5] numba not available: running uncompiled (same numbers, but slow and the timings mean nothing). pip install --user numba coverage", flush=True)

    data = Path(a.data).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    warmup()
    print(f"[b5] compiled in {time.time() - t0:.1f} s", flush=True)

    full, norm, ck = load_s4d(a.model)
    q_b4 = ck["q_b4"]
    q_aug = ck["q_b1aug"]
    R = ck["sigma"] ** 2
    print(f"[b5] loaded {a.model}: H {full.H}, N {full.N}, q_d {q_b4[2]:.3g}", flush=True)

    splits = load_splits(data)

    run_counts = []
    for split_name, loaded_data in splits.items():
        run_counts.append(f"{split_name} {len(loaded_data)}")
    print("[b5] runs: " + ", ".join(run_counts), flush=True)

    # 1. Checks: compiled == torch, live step-by-step == whole run, compiled B1-aug == ekf.py B1-aug
    d_time = splits["test"][0] # the run used for every timing
    T = len(d_time["t"])

    xs_t, _ = run_b3(d_time, full, norm, q_b4, R)
    xs_f, _ = FastB4(full, norm, q_b4, R, ck["dt"]).run(d_time)
    dx = np.abs(xs_f - xs_t).max(0)
    print(f"[b5] compiled vs torch filter on {d_time['name']}: max |diff| theta {dx[0]:.1e} rad, omega {dx[1]:.1e} rad/s (torch is float32, ~1e-5 expected)", flush=True)

    lv = FastB4(full, norm, q_b4, R, ck["dt"])
    z0 = d_time["z"][np.isfinite(d_time["z"])][0]
    lv.reset((z0, 0.0, 0.0))
    if np.isfinite(d_time["z"][0]):
        _update(lv.x, lv.P, float(d_time["z"][0]), lv.R)

    live = LiveB4(lv)
    xs_l = [lv.x.copy()]
    for k in range(1, T):
        live.predict(d_time["r_sub"][k - 1])
        if np.isfinite(d_time["z"][k]):
            live.update(d_time["z"][k])
        else:
            live.finish()
        xs_l.append(lv.x.copy())
    print(f"[b5] live step-by-step vs whole run: max |diff| {np.abs(np.array(xs_l) - xs_f).max():.1e}", flush=True)

    b1aug = FastB4(full, norm, q_aug, R, ck["dt"], use_net=False)
    xa, _ = b1aug.run(d_time)
    xr, _ = run_b1aug(d_time, q_aug, R)
    print(f"[b5] compiled B1-aug vs ekf.py B1-aug: max |diff| {np.abs(xa - xr).max():.1e}", flush=True)

    # 2. Calibration inputs for the resonance index (val, no labels) and fine-tune data (train)
    t0 = time.time()
    mu = norm["mu"]
    sd = norm["sd"]
    y_scale = norm["y_scale"]

    Xval = []
    for d in splits["val"]:
        Xval.append(((features_from_b1aug(d, q_aug, R) - mu) / sd).astype(np.float32))

    Tmin = min(len(X) for X in Xval)
    with torch.no_grad():
        u_cal = full.enc(torch.from_numpy(np.stack([X[:Tmin] for X in Xval]))) # what the S4D modes receive

    Xtr, ytr = [], []
    if a.finetune > 0:
        for d in splits["train"]:
            Xtr.append(((features_from_b1aug(d, q_aug, R) - mu) / sd).astype(np.float32))
            ytr.append((label(d, ServoArmModel()) / y_scale).astype(np.float32))

    print(f"[b5] calibration{' + fine-tune' if a.finetune > 0 else ''} data ready ({time.time() - t0:.0f} s)", flush=True)

    # How each method picks the modes to keep: function n_keep -> (H, n_keep) indices
    methods = [m.strip() for m in a.method.split(",") if m.strip()]
    keepers = {}
    greedy_info = None

    if "greedy" in methods:
        # val chunks with labels, to measure what each bank is worth
        xs, yy = [], []
        for d, X in zip(splits["val"], Xval):
            y = (label(d, ServoArmModel()) / y_scale).astype(np.float32)
            for i in range(0, len(X) - 200 + 1, 200):
                xs.append(X[i:i + 200])
                yy.append(y[i:i + 200])
        Xv_c = torch.tensor(np.stack(xs))
        yv_c = torch.tensor(np.stack(yy))

        order, nll_after = greedy_bank_order(full, Xv_c, yv_c)

        # what each bank is (median over channels): memory length 1/Re(lambda) and oscillation frequency
        with torch.no_grad():
            mem = (1.0 / torch.exp(full.ssm.log_a)).median(0).values
            freq = (full.ssm.omega.abs() / (2 * math.pi)).median(0).values
        print("[b5] greedy order, first pruned -> last kept (bank: memory [s], frequency [Hz]):")
        print("     " + ", ".join(f"{n}: {mem[n]:.2f} s, {freq[n]:.1f} Hz" for n in order))

        greedy_info = {"order": order, "val_nll_after": nll_after, "memory_s": [float(mem[n]) for n in range(full.N)], "freq_hz": [float(freq[n]) for n in range(full.N)]}
        keepers["greedy"] = lambda nk: bank_keep(order, full.H, nk)

    if "resonance" in methods:
        res_score = resonance_scores(full, u_cal)
        keepers["resonance"] = lambda nk: keep_indices(res_score, nk)

    if a.random:
        rnd = torch.rand(full.H, full.N, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        keepers["random"] = lambda nk: keep_indices(rnd, nk)

    Phi = Xval[0].astype(np.float64) # feature rows for the corrector-only timings

    def evaluate(f):
        res = {}
        for s in ("test", "ood"):
            ss = []
            for d in splits[s]:
                ss.append(score(*f.run(d), d, a.skip))

            m = {}
            for k in ("rmse_theta_deg", "rmse_omega", "nees", "nll"):
                m[k] = float(np.mean([x[k] for x in ss]))
            res[s] = m
        return res

    # 3. Reference rows, then every pruned size
    rows = []
    rows.append({"model": "B1-aug (no net)", "score": "-", "modes": 0, "params": 0, "macs": 0,
                 "fast_us": per_step_us(lambda: b1aug.run(d_time), T, a.reps), **flat(evaluate(b1aug))})

    keeps = sorted({int(k) for k in a.keep.split(",") if 0 < int(k) <= full.N}, reverse=True)

    first = list(keepers)[0] # its models are the ones saved as s4d_N<n>.pt for the live estimator
    for score_name, keep_fn in keepers.items():
        for nk in keeps:
            if nk == full.N:
                if score_name != first:
                    continue # the unpruned model is the same for every score
                net = full
                name = "B4 S4D (full)"
                path = out / f"s4d_N{nk}.pt"
                torch.save({**ck}, path) # the full model too, so every size is in one folder
            else:
                net = compact(full, keep_fn(nk))
                net = finetune(net, Xtr, ytr, a.finetune)
                name = f"B5 {score_name}"

                # save the pruned model (same format as s4d.pt); the live estimator loads the first method's ones
                path = out / (f"s4d_N{nk}.pt" if score_name == first else f"s4d_N{nk}_{score_name}.pt")
                torch.save({**ck, "state_dict": net.state_dict(), "N": nk, "pruned_from": full.N, "finetune_epochs": a.finetune}, path)

            f = FastB4(net, norm, q_b4, R, ck["dt"])
            row = {"model": name, "score": score_name, "modes": nk}
            row.update(model_size(net, path))
            row.update(time_model(f, net, d_time, norm, q_b4, R, Phi, a.reps))
            row.update(flat(evaluate(f)))
            rows.append(row)

            print(f"[b5] {name:16s} N={nk:2d}: torch {row['torch_us']:4.0f} us, compiled {row['fast_us']:4.1f} us/step, ssm {row['ssm_us']:4.2f} us | "
                  f"test {row['test_rmse_theta_deg']:.3f} deg {row['test_rmse_omega']:.3f} rad/s, ood {row['ood_rmse_theta_deg']:.3f} / {row['ood_rmse_omega']:.3f}", flush=True)

    # 4. Table: times in microseconds per step, x = speed-up vs the full S4D in the same column
    ref = next(r for r in rows if r["model"] == "B4 S4D (full)")

    print(f"\nOne filter step [us], best of {a.reps} runs. x = speed-up vs full S4D in the same column.")
    print(f"{'model':16s} {'N':>2s} {'params':>6s} {'torch':>6s} {'fast':>6s} {'x':>5s} {'net':>6s} {'x':>5s} {'ssm':>6s} {'x':>5s} {'live':>6s} {'x':>5s}"
          f" {'test th':>7s} {'test om':>7s} {'ood th':>7s} {'ood om':>7s} {'ood NEES':>8s}")

    for r in rows:
        def c(k):
            if k not in r:
                return f"{'-':>6s} {'-':>5s}"
            return f"{r[k]:6.2f} {ref[k] / r[k]:5.2f}"

        torch_col = f"{r['torch_us']:6.0f}" if "torch_us" in r else f"{'-':>6s}"
        print(f"{r['model']:16s} {r['modes'] or '-':>2} {r['params'] or '-':>6} {torch_col} {c('fast_us')} {c('net_us')} {c('ssm_us')} {c('live_us')} "
              f"{r['test_rmse_theta_deg']:7.3f} {r['test_rmse_omega']:7.3f} {r['ood_rmse_theta_deg']:7.3f} {r['ood_rmse_omega']:7.3f} {r['ood_nees']:8.2f}")

    # Size: before vs after pruning (x = how many times smaller than the full S4D)
    print("\nModel size. x = times smaller than the full S4D.")
    print(f"{'model':16s} {'N':>2s} {'params':>6s} {'x':>5s} {'weights KB':>10s} {'state floats':>12s} {'x':>5s} {'MACs/step':>9s} {'x':>5s} {'file KB':>8s} {'x':>5s}")
    for r in rows:
        if "file_kb" not in r:
            continue
        print(f"{r['model']:16s} {r['modes']:>2} {r['params']:6d} {ref['params'] / r['params']:5.2f} {r['weights_kb']:10.1f} {r['state_floats']:12d} "
              f"{ref['state_floats'] / r['state_floats']:5.1f} {r['macs']:9d} {ref['macs'] / r['macs']:5.2f} {r['file_kb']:8.1f} {ref['file_kb'] / r['file_kb']:5.2f}")

    # One-line summary per pruned size: what pruning bought (size and speed) and what it cost (accuracy)
    print(f"\nSummary vs full S4D (N={full.N}): size, compiled filter step time, test / ood speed error")
    for r in rows:
        if not r["model"].startswith("B5"):
            continue
        print(f"  {r['model']:16s} N={r['modes']:2d}: params {100 * (r['params'] / ref['params'] - 1):+4.0f}%, "
              f"memory state {100 * (r['state_floats'] / ref['state_floats'] - 1):+4.0f}%, "
              f"step {ref['fast_us'] / r['fast_us']:.2f}x faster (modes alone {ref['ssm_us'] / r['ssm_us']:.1f}x), "
              f"speed error test {100 * (r['test_rmse_omega'] / ref['test_rmse_omega'] - 1):+4.0f}%, ood {100 * (r['ood_rmse_omega'] / ref['ood_rmse_omega'] - 1):+4.0f}%")
    print(f"  (old torch filter: {ref['torch_us']:.0f} us/step for the full S4D; compiled: {ref['fast_us']:.1f} us/step = {ref['torch_us'] / ref['fast_us']:.0f}x faster before any pruning)")

    with open(out / "prune_table.csv", "w", newline="") as fh:
        fieldnames = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    (out / "prune_results.json").write_text(json.dumps({"args": vars(a), "numba": HAVE_NUMBA, "greedy": greedy_info, "rows": rows}, indent=1))

    print(f"\n[b5] saved {out}/prune_table.csv, prune_results.json and s4d_N*.pt (live: kind:=s4d model:={out}/s4d_N4.pt)")

if __name__ == "__main__":
    main()
