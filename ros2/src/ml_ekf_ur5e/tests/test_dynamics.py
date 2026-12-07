"""Checks of the nominal dynamics against MuJoCo's own model of the UR5e.

    MENAGERIE=~/mujoco_menagerie python3 tests/test_dynamics.py      (or python -m pytest tests)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml_ekf_ur5e.dynamics import forward_dynamics, kinematics, load_mjcf, mass_and_bias  # noqa: E402
from ml_ekf_ur5e.ekf import ArmModel  # noqa: E402

CFG = json.loads((ROOT / "config" / "ur5e.json").read_text())
PATH = os.path.expandvars(CFG["model"]["mjcf"])
CHAIN = load_mjcf(PATH, CFG["model"]["joints"], CFG["nominal"]["armature"])
HOME = np.array(CFG["model"]["home"])
N = 6


def test_matches_mujoco():
    """M(q) and c + g agree with MuJoCo's mj_fullM and qfrc_bias at random states around home."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(PATH)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    for _ in range(20):
        q, qd = HOME + rng.uniform(-1.5, 1.5, N), rng.uniform(-3, 3, N)
        d.qpos[:], d.qvel[:] = q, qd
        mujoco.mj_forward(m, d)
        Mf = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, Mf)
        M, b = mass_and_bias(CHAIN, q, qd)
        assert np.abs(M - Mf).max() < 1e-6 * np.abs(Mf).max()
        assert np.abs(b - d.qfrc_bias).max() < 1e-6 * np.abs(d.qfrc_bias).max()


def test_energy_conserved_free_swing():
    """No torque, no damping: kinetic + potential energy stays constant."""
    def energy(q, w):
        M, _ = mass_and_bias(CHAIN, q, w)
        _, p, _, _ = kinematics(CHAIN, q)
        return 0.5 * w @ M @ w + (CHAIN.mass * p[:, 2]).sum() * CHAIN.g
    q, w, h = HOME + np.array([0.3, 0.5, -0.7, 0.4, 1.0, -0.2]), np.array([1.0, -1.0, 2.0, 0.5, 3.0, 1.0]), 1e-4
    E0 = energy(q, w)
    f = lambda x: np.r_[x[N:], forward_dynamics(CHAIN, x[:N], x[N:], np.zeros(N))]  # noqa: E731
    for _ in range(2000):
        x = np.r_[q, w]
        k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q, w = x[:N], x[N:]
    assert abs(energy(q, w) - E0) < 1e-6 * max(1.0, abs(E0))


def test_jacobian_matches_fine_step():
    """The 5-sub-step Jacobian the EKF uses is close to a 10-sub-step one (the PD loop is stiff on the UR5e)."""
    nm = CFG["nominal"]
    m = ArmModel(CHAIN, np.array(nm["kp"], float), np.array(nm["kd"], float), np.array(nm["b"], float))
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(10):
        x = np.r_[HOME + rng.uniform(-1, 1, N), rng.uniform(-3, 3, N)][None]
        r = np.tile(HOME + rng.uniform(-1, 1, N), (10, 1))
        _, F2 = m.step_jac(x, r, 0.01, 5)
        _, F10 = m.step_jac(x, r, 0.01, 10)
        worst = max(worst, np.abs(F2 - F10).max() / np.abs(F10).max())
    print(f"  worst relative Jacobian gap 5 vs 10 sub-steps: {worst:.2e}")
    assert worst < 5e-3


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
