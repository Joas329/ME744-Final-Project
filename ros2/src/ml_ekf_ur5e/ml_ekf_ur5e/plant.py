"""The TRUE plant: the UR5e's MuJoCo model (MuJoCo Menagerie), headless, driven by 6 true servos.

On top of the Menagerie model the true plant adds (config "true_joint") joint dry friction, extra viscous
damping and an unmodelled payload on the flange; the nominal servo sanity run adds none of them.

MuJoCo runs at 1 ms. The arm's position actuators from the MJCF are switched off (gain 0), and each arm joint
gets the true_servo.py torque instead (delay, deadband, PD, torque-speed clip, first-order lag), recomputed
every physics step and applied through qfrc_applied, like the servo node answering every /joint_states.
MuJoCo adds what the joint itself does: damping, armature and dry friction (frictionloss), plus the full
multi-body dynamics, joint limits, and the gripper held closed by its own actuator.
servo = "nominal": the ideal PD servo, and frictionloss set to 0, so only the jaw and the integrator differ
from the filter's model (sanity check).

Commands (servo_command.py) and sensors (angle_sensor.py) are as in the 3-joint rig: 50 Hz command ticks,
20 Hz angle per joint with independent drop-outs. Output: the recorder.py layout on the 10 ms grid.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np


def command_fn(cfg: dict, mode: str, rng: np.random.Generator, duration: float):
    """r(t): the target published at the last 50 Hz tick at or before t (per joint)."""
    c = cfg["command"]
    lo, hi = command_range(cfg)
    n = len(lo)
    period = 1.0 / c["rate"]
    ticks = c["phase"] + period * np.arange(int(duration / period) + 2)
    if mode == "steps":
        hold, stag = np.array(c["hold"]), np.array(c["stagger"])
        nstep = int(duration / hold.min()) + 3
        vals = rng.uniform(lo, hi, size=(nstep, n))
        idx = np.clip(np.floor((ticks[:, None] + stag * hold) / hold).astype(int), 0, nstep - 1)
        r_ticks = vals[idx, np.arange(n)]
    elif mode == "sine":
        sn = c["sine"]
        mid, amp, fs = 0.5 * (lo + hi), np.array(sn["amp"]), np.array(sn["freq_scale"])
        ph = rng.uniform(0, 2 * np.pi, n)
        r_ticks = np.clip(mid + amp * np.sin(2 * np.pi * sn["freq"] * fs * ticks[:, None] + ph), lo, hi)
    elif mode == "chirp":
        ch = c["chirp"]
        mid, amp, fs = 0.5 * (lo + hi), np.array(ch["amp"]), np.array(ch["freq_scale"])
        tc = (ticks[:, None] + rng.uniform(0, ch["sweep"], n)) % ch["sweep"]
        kk = (ch["f1"] - ch["f0"]) / ch["sweep"]
        r_ticks = np.clip(mid + amp * np.sin(2 * np.pi * fs * (ch["f0"] * tc + 0.5 * kk * tc ** 2)), lo, hi)
    else:
        raise ValueError(mode)

    def r(t):
        i = np.searchsorted(ticks, np.asarray(t) + 1e-12, side="right") - 1
        return r_ticks[np.clip(i, 0, None)]
    r.ticks, r.values = ticks, r_ticks          # the 50 Hz command ticks themselves (the live sim publishes them)
    return r


def kv_parse(s: str) -> dict:
    """'a=1,b=2.5' -> {'a': 1.0, 'b': 2.5} (the launch-argument format of make_dataset)."""
    return {k.strip(): float(v) for k, v in (x.split("=") for x in s.split(",") if x.strip())} if s else {}


def apply_overrides(cfg: dict, command_params: dict | None = None, servo_params: dict | None = None) -> dict:
    """A copy of cfg with one run's command shape and (OOD) servo changes, as make_dataset passes them."""
    import copy
    cfg = copy.deepcopy(cfg)
    c, ts = cfg["command"], cfg["true_servo"]
    n = len(cfg["model"]["joints"])
    for k, v in (command_params or {}).items():
        if k == "hold":
            c["hold"] = [v] * n
        elif k == "amp":
            c["sine"]["amp"] = [v] * n
            c["chirp"]["amp"] = [v] * n
        elif k == "freq":
            c["sine"]["freq"] = v
        elif k in ("f0", "f1", "sweep"):
            c["chirp"][k] = v
        else:
            raise KeyError(f"unknown command param {k}")
    for k, v in (servo_params or {}).items():
        if k in ("delay", "deadband", "act_tau", "omega_noload"):
            ts[k] = [v] * n
        elif k == "tau_stall_scale":
            ts["tau_stall"] = [t * v for t in ts["tau_stall"]]
        else:
            raise KeyError(f"unknown servo param {k}")
    return cfg


def command_range(cfg: dict):
    home, span = np.array(cfg["model"]["home"]), np.array(cfg["command"]["span"])
    return home - span, home + span


class TrueServos:
    """true_servo.TrueServo, vectorised over the joints."""

    def __init__(self, ts: dict) -> None:
        self.p = {k: np.asarray(v, float) for k, v in ts.items() if not k.startswith("_")}
        self.tau_a = np.zeros(len(self.p["kp"]))

    def torque(self, r, q, w, h: float) -> np.ndarray:
        p = self.p
        e = r - q
        e_db = np.sign(e) * np.maximum(np.abs(e) - p["deadband"], 0.0)
        cmd = p["kp"] * e_db - p["kd"] * w
        u = w / p["omega_noload"]
        cmd = np.clip(cmd, -p["tau_stall"] * np.clip(1 + u, 0, 1), p["tau_stall"] * np.clip(1 - u, 0, 1))
        self.tau_a += (cmd - self.tau_a) * (1 - np.exp(-h / p["act_tau"]))
        return self.tau_a


def load_mujoco(cfg: dict, servo: str):
    path = os.path.expandvars(cfg["model"]["mjcf"])
    tj = cfg.get("true_joint", {})
    spec = mujoco.MjSpec.from_file(path)
    if servo == "true" and tj.get("payload"):
        pl = tj["payload"]
        I = 0.4 * pl["mass"] * 0.03 ** 2                       # a 3 cm solid sphere
        spec.body(pl["body"]).add_body(name="payload", pos=pl["pos"], mass=pl["mass"], inertia=[I, I, I])
    m = spec.compile()
    m.opt.timestep = cfg["sim"]["dt_phys"]
    if not cfg["sim"].get("contacts", False):
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    arm = [m.joint(j).id for j in cfg["model"]["joints"]]
    dof = np.array([m.jnt_dofadr[j] for j in arm])
    qadr = np.array([m.jnt_qposadr[j] for j in arm])
    for name in cfg["model"]["actuators"]:                    # arm actuators off: torque comes from our servos
        a = m.actuator(name).id
        m.actuator_gainprm[a, :] = 0.0
        m.actuator_biasprm[a, :] = 0.0
    if servo == "true":
        m.dof_frictionloss[dof] = tj.get("frictionloss", 0.0)
        m.dof_damping[dof] += np.asarray(tj.get("damping", 0.0))
    else:
        m.dof_frictionloss[dof] = 0.0
    return m, dof, qadr


def simulate(cfg: dict, mode: str, seed: int, duration: float, servo: str = "true") -> dict:
    rng = np.random.default_rng(seed)
    s, sens, nom = cfg["sim"], cfg["sensor"], cfg["nominal"]
    m, dof, qadr = load_mujoco(cfg, servo)
    d = mujoco.MjData(m)
    n, h, dt, n_sub = len(dof), s["dt_phys"], s["dt"], s["n_sub"]
    r = command_fn(cfg, mode, rng, duration)
    servos = TrueServos(cfg["true_servo"])
    delay = servos.p["delay"]
    d.qpos[qadr] = r(0.0)                                     # start at rest at the first target
    mujoco.mj_forward(m, d)
    N, per = int(round(duration / h)), int(round(dt / h))
    Q, W = np.zeros((N // per + 1, n)), np.zeros((N // per + 1, n))
    kp, kd = np.asarray(nom["kp"]), np.asarray(nom["kd"])
    for i in range(N + 1):
        q, w = d.qpos[qadr].copy(), d.qvel[dof].copy()
        if i % per == 0:
            Q[i // per], W[i // per] = q, w
        if i == N:
            break
        t = i * h
        if servo == "true":
            rd = np.array([r(t - delay[j])[j] for j in range(n)])
            tau = servos.torque(rd, q, w, h)
        else:
            tau = kp * (r(t) - q) - kd * w
        d.qfrc_applied[dof] = tau
        mujoco.mj_step(m, d)
    T = len(Q)
    t = dt * np.arange(T)
    per_s = int(round(1.0 / (sens["rate"] * dt)))
    z = np.full((T, n), np.nan)
    ks = np.arange(0, T, per_s)
    z[ks] = Q[ks] + sens["sigma"] * rng.standard_normal((len(ks), n))
    z[ks] = np.where(rng.random((len(ks), n)) < sens["p_drop"], np.nan, z[ks])
    return {"t": t, "dt": dt, "r": r(t), "r_sub": r(t[:, None] + dt * np.arange(n_sub) / n_sub), "z": z,
            "theta_true": Q, "omega_true": W, "mode": mode, "seed": seed, "servo": servo}


class ArmSim:
    """The same true plant, stepped 10 ms at a time (for the live ROS sim node). Commands come from command_fn."""

    def __init__(self, cfg: dict, mode: str = "steps", seed: int = 0, servo: str = "true", duration: float = 3600.0):
        self.cfg, self.servo = cfg, servo
        self.rng = np.random.default_rng(seed)
        s = cfg["sim"]
        self.m, self.dof, self.qadr = load_mujoco(cfg, servo)
        self.d = mujoco.MjData(self.m)
        self.h, self.dt = s["dt_phys"], s["dt"]
        self.per = int(round(self.dt / self.h))
        self.r = command_fn(cfg, mode, self.rng, duration)
        self.servos = TrueServos(cfg["true_servo"])
        self.delay = self.servos.p["delay"]
        nom = cfg["nominal"]
        self.kp, self.kd = np.asarray(nom["kp"], float), np.asarray(nom["kd"], float)
        self.n = len(self.dof)
        self.i = 0                                              # physics step counter
        self.tau = np.zeros(self.n)                             # last applied joint torque
        self.d.qpos[self.qadr] = self.r(0.0)
        mujoco.mj_forward(self.m, self.d)

    @property
    def t(self) -> float:
        return self.i * self.h

    def state(self):
        return self.d.qpos[self.qadr].copy(), self.d.qvel[self.dof].copy()

    def step(self) -> None:
        """Advance one filter step (dt) in physics steps of h."""
        for _ in range(self.per):
            q, w = self.state()
            t = self.t
            if self.servo == "true":
                rd = np.array([self.r(t - self.delay[j])[j] for j in range(self.n)])
                tau = self.servos.torque(rd, q, w, self.h)
            else:
                tau = self.kp * (self.r(t) - q) - self.kd * w
            self.d.qfrc_applied[self.dof] = tau
            self.tau = tau
            mujoco.mj_step(self.m, self.d)
            self.i += 1

    def measure(self) -> np.ndarray:
        """One sensor sample of every joint angle (NaN = dropped)."""
        sens = self.cfg["sensor"]
        q, _ = self.state()
        z = q + sens["sigma"] * self.rng.standard_normal(self.n)
        return np.where(self.rng.random(self.n) < sens["p_drop"], np.nan, z)
