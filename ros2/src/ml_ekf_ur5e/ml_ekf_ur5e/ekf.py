"""B1 (12 states) and B1-aug (18 states) EKFs for the 6-joint UR5e. Same code as the SO-101 ekf.py; the chain now
comes from the MuJoCo model (dynamics.load_mjcf) since the Menagerie UR5e ships no URDF.

B1:     x = [q1..q6, w1..w6]
        q' = w,   M(q) w' = kp (r - q) - (kd + b) w - (c + g)(q, w)
B1-aug: x = [q, w, d1..d6], d = unknown extra angular acceleration per joint (random walk), as in the 1-DOF filter.
Prediction: 10 RK4 sub-steps per 10 ms with the targets actually commanded. Update: z_j = q_j + v_j for the
joints that delivered a sample. F: central differences of the step (2 sub-steps). Batched over B filters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import Chain, forward_dynamics


@dataclass
class ArmModel:
    """B1 model. Arrays kp, kd, b have one entry per joint."""
    arm: Chain
    kp: np.ndarray
    kd: np.ndarray
    b: np.ndarray
    n_jac: int = 5      # RK4 sub-steps for the Jacobian: the UR5e PD loop is stiffer than the SO-101's (2 ms, not 5 ms)
    aug = False

    @property
    def nx(self) -> int:
        return 2 * self.arm.n

    def f(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        n = self.arm.n
        q, w = x[..., :n], x[..., n:2 * n]
        tau = self.kp * (r - q) - (self.kd + self.b) * w
        return np.concatenate([w, forward_dynamics(self.arm, q, w, tau)], -1)

    def step(self, x: np.ndarray, r_sub: np.ndarray, dt: float) -> np.ndarray:
        """Advance x (..., nx) by dt in len(r_sub) RK4 sub-steps; r_sub (n_sub, n)."""
        h = dt / len(r_sub)
        for r in r_sub:
            k1 = self.f(x, r)
            k2 = self.f(x + 0.5 * h * k1, r)
            k3 = self.f(x + 0.5 * h * k2, r)
            k4 = self.f(x + h * k3, r)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def eps(self) -> np.ndarray:
        n = self.arm.n
        return np.r_[np.full(n, 1e-6), np.full(n, 1e-5), np.full(self.nx - 2 * n, 1e-3)]

    def step_jac(self, x: np.ndarray, r_sub: np.ndarray, dt: float, n_jac: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """x (B, nx) -> x_next (B, nx) with all sub-steps, and F (B, nx, nx) by central differences of the same
        step taken with n_jac RK4 sub-steps (r averaged over each). The mean needs the fine sub-steps
        to catch WHEN r changed; the Jacobian only needs the local linear dynamics. On the UR5e 2 ms RK4 steps match
        a 1 ms Jacobian to ~4e-4 (5 ms ones only to ~3e-2: the fast PD pole reaches ~150 rad/s)."""
        n_jac = n_jac or self.n_jac
        nx = x.shape[1]
        h = self.eps()
        e = np.diag(h)
        X = np.concatenate([x[:, None] + e, x[:, None] - e], 1)    # (B, 2 nx, nx)
        Y = self.step(X, r_sub.reshape(n_jac, -1, r_sub.shape[-1]).mean(1), dt)
        F = (Y[:, :nx] - Y[:, nx:]).transpose(0, 2, 1) / (2 * h)
        return self.step(x, r_sub, dt), F


@dataclass
class AugArmModel(ArmModel):
    """B1-aug model: x = [q, w, d]."""
    aug = True

    @property
    def nx(self) -> int:
        return 3 * self.arm.n

    def f(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        n = self.arm.n
        base = super().f(x[..., :2 * n], r)
        return np.concatenate([base[..., :n], base[..., n:] + x[..., 2 * n:], np.zeros_like(x[..., 2 * n:])], -1)


class BatchEKF:
    """B filters with the same model and data but their own Q (e.g. a tuning grid).
    q: (B, nx) process-noise intensities, Q = diag(q) dt."""

    def __init__(self, model: ArmModel, dt: float, q: np.ndarray, R: float, x0: np.ndarray, P0: np.ndarray) -> None:
        self.model, self.dt, self.R = model, dt, R
        q = np.atleast_2d(np.asarray(q, float))
        self.B, nx = q.shape
        assert nx == model.nx
        self.Q = q[:, :, None] * np.eye(nx) * dt
        self.x = np.broadcast_to(np.asarray(x0, float), (self.B, nx)).copy()
        self.P = np.broadcast_to(np.asarray(P0, float), (self.B, nx, nx)).copy()
        self.dead = np.zeros(self.B, bool)    # filters that blew up (bad grid points); frozen, reported as NaN

    def _check(self) -> None:
        n = self.model.arm.n
        bad = ~np.isfinite(self.x).all(1) | ~np.isfinite(self.P).all((1, 2)) | (np.abs(self.x[:, n:2 * n]) > 1e3).any(1)
        self.dead |= bad
        if self.dead.any():
            self.x[self.dead] = 0.0
            self.P[self.dead] = np.eye(self.model.nx)

    def predict(self, r_sub: np.ndarray) -> None:
        self.x, F = self.model.step_jac(self.x, r_sub, self.dt)
        self.P = F @ self.P @ F.transpose(0, 2, 1) + self.Q
        self._check()

    def update(self, z: np.ndarray) -> None:
        """z (n,) joint angles, NaN where that joint's sample was lost."""
        m = np.flatnonzero(np.isfinite(z))
        if len(m) == 0:
            return
        nx = self.model.nx
        H = np.eye(nx)[m]                                       # (p, nx)
        y = z[m] - self.x[:, m]                                 # (B, p)
        PHt = self.P[:, :, m]                                   # (B, nx, p)
        S = PHt[:, m, :] + self.R * np.eye(len(m))              # (B, p, p)
        bad = ~np.isfinite(S).all((1, 2)) | (np.linalg.det(S) <= 0)
        if bad.any():                                           # a grid point gone numerically wrong: drop it
            self.dead |= bad
            S[bad] = np.eye(len(m))
        K = np.linalg.solve(S, PHt.transpose(0, 2, 1)).transpose(0, 2, 1)   # P H^T S^-1 (S symmetric)
        self.x = self.x + np.einsum("bij,bj->bi", K, y)
        IKH = np.eye(nx) - K @ H
        self.P = IKH @ self.P @ IKH.transpose(0, 2, 1) + self.R * K @ K.transpose(0, 2, 1)   # Joseph form
        self._check()


def run_ekf(model: ArmModel, run: dict, q: np.ndarray, R: float, P0_sd=(0.1, 1.0, 50.0)) -> tuple[np.ndarray, np.ndarray]:
    """Filter a whole run with B settings at once. Returns x (T, B, nx) and the (theta, omega) block of the
    covariance P (T, B, 2n, 2n). x[k] uses z[k]; step k-1 -> k uses r_sub[k-1]. Starts at the first sample."""
    n = model.arm.n
    z, r_sub = run["z"], run["r_sub"]
    k0 = int(np.flatnonzero(np.all(np.isfinite(z), 1))[0])
    x0 = np.zeros(model.nx)
    x0[:n] = z[k0]
    sd = np.repeat(P0_sd[: model.nx // n], n)
    f = BatchEKF(model, run["dt"], q, R, x0, np.diag(sd ** 2))
    T = len(z)
    xs = np.full((T, f.B, model.nx), np.nan)
    Ps = np.full((T, f.B, 2 * n, 2 * n), np.nan)
    with np.errstate(all="ignore"):           # overflow in grid points that blow up (caught by _check)
        for k in range(k0, T):
            if k > k0:
                f.predict(r_sub[k - 1])
            f.update(z[k])
            xs[k], Ps[k] = f.x, f.P[:, : 2 * n, : 2 * n]
            xs[k, f.dead] = np.nan
    return xs, Ps
