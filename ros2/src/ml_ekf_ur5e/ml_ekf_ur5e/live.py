"""A fast single-filter EKF for running live (the ROS estimator node), same model as ekf.py.

The offline BatchEKF evaluates the NumPy chain dynamics in batches; for ONE filter that costs ~25 ms per
10 ms step, too slow for real time. Here the nominal model is evaluated with MuJoCo itself (mj_forward on the
Menagerie UR5e with no friction, no payload, no contacts, no joint limits; tests/test_dynamics.py shows it is
the same M and c + g as the NumPy chain to 1e-15), and the Jacobian is F = expm(A dt), with A = df/dx by central
differences at the start of the step. Same states, same Q and R, same update as ekf.py.

    f = LiveEKF(cfg, "b1aug", q_omega=100.0, q_d=3.16e6, x0_theta=z0)
    f.predict(r_sub)   # r_sub (n_sub, 6): the targets in force over the step
    f.update(z)        # z (6,), NaN where a joint's sample was lost
    f.x, f.P
"""

from __future__ import annotations

import os

import mujoco
import numpy as np


def expm(A: np.ndarray) -> np.ndarray:
    """Matrix exponential by scaling and squaring + 10-term Taylor (fine for ||A|| up to ~10)."""
    s = max(0, int(np.ceil(np.log2(max(np.abs(A).sum(1).max(), 1e-12)))) + 1)
    X = A / 2 ** s
    E, T = np.eye(len(A)), np.eye(len(A))
    for k in range(1, 11):
        T = T @ X / k
        E = E + T
    for _ in range(s):
        E = E @ E
    return E


class MjNominal:
    """Nominal arm dynamics with MuJoCo: qdd = M^-1 (kp (r - q) - (kd + b) w - c - g)."""

    def __init__(self, cfg: dict) -> None:
        nm = cfg["nominal"]
        m = mujoco.MjModel.from_xml_path(os.path.expandvars(cfg["model"]["mjcf"]))
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        jid = [m.joint(j).id for j in cfg["model"]["joints"]]
        self.dof = np.array([m.jnt_dofadr[j] for j in jid])
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        assert m.nv == len(jid), "every DOF of the model must be an arm joint"
        m.dof_frictionloss[:] = 0.0
        m.dof_damping[:] = 0.0
        m.dof_armature[self.dof] = nm["armature"]
        m.actuator_gainprm[:] = 0.0
        m.actuator_biasprm[:] = 0.0
        self.m, self.d = m, mujoco.MjData(m)
        self.kp, self.kd, self.b = (np.asarray(nm[k], float) for k in ("kp", "kd", "b"))
        self.n = len(jid)

    def qdd(self, q, w, r) -> np.ndarray:
        d = self.d
        d.qpos[self.qadr], d.qvel[self.dof] = q, w
        d.qfrc_applied[self.dof] = self.kp * (r - q) - (self.kd + self.b) * w
        mujoco.mj_forward(self.m, d)
        return d.qacc[self.dof].copy()


class LiveEKF:
    def __init__(self, cfg: dict, kind: str, q_omega: float, q_d: float = 0.0, x0_theta=None,
                 dt: float = 0.01, sigma: float | None = None) -> None:
        self.dyn = MjNominal(cfg)
        n = self.n = self.dyn.n
        self.aug = kind == "b1aug"
        self.nx = (3 if self.aug else 2) * n
        fc = cfg["filter"]
        self.dt = dt
        self.R = (cfg["sensor"]["sigma"] if sigma is None else sigma) ** 2
        q = np.r_[np.zeros(n), np.full(n, q_omega)] if not self.aug else np.r_[np.zeros(n), np.full(n, q_omega), np.full(n, q_d)]
        self.Q = np.diag(q) * dt
        self.x = np.zeros(self.nx)
        if x0_theta is not None:
            self.x[:n] = x0_theta
        sd = np.r_[np.full(n, fc["P0_theta"]), np.full(n, fc["P0_omega"])] if not self.aug else \
            np.r_[np.full(n, fc["P0_theta"]), np.full(n, fc["P0_omega"]), np.full(n, fc["P0_d"])]
        self.P = np.diag(sd ** 2)
        self.P0 = self.P.copy()
        self.resets = 0
        self.eps = np.r_[np.full(n, 1e-6), np.full(n, 1e-5), np.full(self.nx - 2 * n, 1e-3)]
        self.a_extra = np.zeros(n)       # an extra joint acceleration held over the next step (the GRU's, for B3)

    def f(self, x, r) -> np.ndarray:
        n = self.n
        a = self.dyn.qdd(x[:n], x[n:2 * n], r) + self.a_extra
        if self.aug:
            return np.r_[x[n:2 * n], a + x[2 * n:], np.zeros(n)]
        return np.r_[x[n:2 * n], a]

    def predict(self, r_sub) -> None:
        r_sub = np.asarray(r_sub, float)
        rm = r_sub[len(r_sub) // 2]
        A = np.empty((self.nx, self.nx))
        for i in range(self.nx):                  # A = df/dx by central differences
            e = np.zeros(self.nx)
            e[i] = self.eps[i]
            A[:, i] = (self.f(self.x + e, rm) - self.f(self.x - e, rm)) / (2 * self.eps[i])
        F = expm(A * self.dt)
        x, h = self.x, self.dt / len(r_sub)
        for r in r_sub:                           # RK4 sub-steps, as in ekf.py
            k1 = self.f(x, r)
            k2 = self.f(x + 0.5 * h * k1, r)
            k3 = self.f(x + 0.5 * h * k2, r)
            k4 = self.f(x + h * k3, r)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.x = self._guard(x)
        self.P = F @ self.P @ F.T + self.Q

    W_MAX = 10.0    # rad/s: 3x the UR5e speed limit. A speed estimate beyond it is the filter running away, not the arm

    def _guard(self, x: np.ndarray) -> np.ndarray:
        """Keep the state physical. With a loose d (q_d ~ 3e6), a long sensor gap during a fast move can let the
        speed estimate run away (seen on 3 of 108 dataset runs: hundreds of rad/s, then NaN). Clip the speeds to
        +-W_MAX, and if anything is no longer finite, restart from the last angles with the initial covariance."""
        n = self.n
        if not np.isfinite(x).all() or not np.isfinite(self.P).all():
            self.resets += 1
            q = self.x[:n] if np.isfinite(self.x[:n]).all() else np.zeros(n)
            x = np.r_[q, np.zeros(self.nx - n)]
            self.P = self.P0.copy()
            return x
        x = x.copy()
        x[n:2 * n] = np.clip(x[n:2 * n], -self.W_MAX, self.W_MAX)
        return x

    def update(self, z) -> np.ndarray:
        """Returns the normalised innovation y / sqrt(S_jj) per joint (NaN where there was no sample)."""
        z = np.asarray(z, float)
        nu = np.full(self.n, np.nan)
        m = np.flatnonzero(np.isfinite(z))
        if len(m) == 0:
            return nu
        H = np.eye(self.nx)[m]
        S = self.P[np.ix_(m, m)] + self.R * np.eye(len(m))
        K = np.linalg.solve(S, self.P[m, :]).T
        y = z[m] - self.x[m]
        nu[m] = y / np.sqrt(np.diag(S))
        self.x = self.x + K @ y
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ self.P @ IKH.T + self.R * K @ K.T
        return nu


def run_live(cfg: dict, kind: str, run: dict, q_omega: float, q_d: float = 0.0):
    """Replay a simulated run through LiveEKF (to compare with ekf.run_ekf). Returns x (T, nx), P (T, 2n, 2n)."""
    z, r_sub = run["z"], run["r_sub"]
    k0 = int(np.flatnonzero(np.all(np.isfinite(z), 1))[0])
    f = LiveEKF(cfg, kind, q_omega, q_d, x0_theta=z[k0], dt=run["dt"])
    T, n = len(z), f.n
    xs, Ps = np.full((T, f.nx), np.nan), np.full((T, 2 * n, 2 * n), np.nan)
    for k in range(k0, T):
        if k > k0:
            f.predict(r_sub[k - 1])
        f.update(z[k])
        xs[k], Ps[k] = f.x, f.P[:2 * n, :2 * n]
    return xs, Ps
