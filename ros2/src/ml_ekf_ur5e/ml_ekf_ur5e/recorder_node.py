"""Recorder for the UR5e rig: logs one run to a single .npz on the filter's 10 ms grid (6 joints).

Same idea as ml_ekf/recorder.py (1-DOF). The file has the same keys as plant.simulate(), so the offline code
(ekf.run_ekf, experiment.score, the GRU training) reads recorded runs and simulated runs the same way.

    ros2 run ml_ekf_ur5e recorder --ros-args -p use_sim_time:=true -p out:=~/ml_ekf_runs/ur5e/run.npz -p duration:=30.0
Sub: /joint_states (truth), /ur5e/angle_meas, /ur5e/target, /ur5e/torque, and per live estimator <name>
     /estimators/<name>/joint_states and /std
Saves: t (T,), dt, sigma, joints, r (T, 6) target in force at t_k, r_sub (T, 10, 6) targets over step k -> k+1,
       z (T, 6) sensor (NaN = no sample), theta_true / omega_true (T, 6), tau (T, 6) applied torque,
       est_<name>_x (T, 12 or 18) and est_<name>_sd (T, 12) for each estimator (NaN where missing).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .common import from_stamp, load_config


class Recorder(Node):
    def __init__(self) -> None:
        super().__init__("recorder")
        p = {k: self.declare_parameter(k, v).value for k, v in
             {"config": "", "out": "~/ml_ekf_runs/ur5e/run.npz", "duration": 30.0, "estimators": "", "n_sub": 10,
              "meta": ""}.items()}
        cfg = load_config(p["config"])
        self.joints = cfg["model"]["joints"]
        self.dt, self.n_sub = cfg["sim"]["dt"], int(p["n_sub"])
        self.sigma = cfg["sensor"]["sigma"]
        self.out = Path(os.path.expanduser(p["out"]))
        self.duration, self.meta = float(p["duration"]), p["meta"]
        self.names = [s.strip() for s in p["estimators"].split(",") if s.strip()]
        self.js, self.zm, self.tg, self.tq = {}, {}, [], {}
        self.est = {n: {} for n in self.names}
        self.sd = {n: {} for n in self.names}
        self.t_last_sd = {n: None for n in self.names}
        self.done = False
        self.create_subscription(JointState, "/joint_states", self.on_js, 1000)
        self.create_subscription(JointState, "/ur5e/angle_meas", lambda m: self.zm.__setitem__(self.k(m), self.ordered(m.position, m)), 100)
        self.create_subscription(JointState, "/ur5e/target", lambda m: self.tg.append((from_stamp(m.header.stamp), self.ordered(m.position, m))), 500)
        self.create_subscription(JointState, "/ur5e/torque", lambda m: self.tq.__setitem__(self.k(m), self.ordered(m.effort, m)), 1000)
        for n in self.names:
            self.create_subscription(JointState, f"/estimators/{n}/joint_states", lambda m, n=n: self.on_est(n, m), 1000)
            self.create_subscription(Float64MultiArray, f"/estimators/{n}/std", lambda m, n=n: self.on_sd(n, m), 1000)
        self.get_logger().info(f"recording to {self.out} for {self.duration} s" + (f" (+ {', '.join(self.names)})" if self.names else ""))

    def k(self, m) -> int:
        return int(round(from_stamp(m.header.stamp) / self.dt))

    def ordered(self, vals, m) -> np.ndarray:
        idx = {nm: i for i, nm in enumerate(m.name)}
        return np.array([vals[idx[j]] for j in self.joints], float)

    def on_js(self, m: JointState) -> None:
        k = self.k(m)
        self.js[k] = (self.ordered(m.position, m), self.ordered(m.velocity, m))
        if self.duration and self.tg and k * self.dt - self.tg[0][0] >= self.duration:
            self.done = True

    def on_est(self, n: str, m: JointState) -> None:
        k = self.k(m)
        x = np.r_[self.ordered(m.position, m), self.ordered(m.velocity, m)]
        if m.effort:
            x = np.r_[x, self.ordered(m.effort, m)]
        self.est[n][k] = x
        self.t_last_sd[n] = k                     # the /std message right after belongs to this step

    def on_sd(self, n: str, m: Float64MultiArray) -> None:
        if self.t_last_sd[n] is not None:
            self.sd[n][self.t_last_sd[n]] = np.array(m.data, float)

    def save(self) -> None:
        if not self.tg or len(self.js) < 2:
            self.get_logger().warn("nothing to save: no /ur5e/target or /joint_states received")
            return
        n = len(self.joints)
        tg_t = np.array([a for a, _ in self.tg])
        tg_v = np.stack([b for _, b in self.tg])
        order = np.argsort(tg_t, kind="stable")
        tg_t, tg_v = tg_t[order], tg_v[order]
        k0 = int(np.ceil(tg_t[0] / self.dt - 1e-9))
        k1 = max(self.js)
        ks = np.arange(k0, k1 + 1)
        t = ks * self.dt

        def hold(tt):
            i = np.searchsorted(tg_t, tt + 1e-9, side="right") - 1
            return tg_v[np.clip(i, 0, None)]

        def grid(d, width):
            a = np.full((len(ks), width), np.nan)
            for j, k in enumerate(ks):
                if k in d:
                    a[j] = d[k]
            return a

        th = grid({k: v[0] for k, v in self.js.items()}, n)
        om = grid({k: v[1] for k, v in self.js.items()}, n)
        out = {"t": t, "dt": self.dt, "sigma": self.sigma, "joints": np.array(self.joints),
               "r": hold(t), "r_sub": hold(t[:, None] + self.dt * np.arange(self.n_sub) / self.n_sub),
               "z": grid(self.zm, n), "theta_true": th, "omega_true": om, "tau": grid(self.tq, n), "meta": self.meta}
        for nm in self.names:
            w = max((len(v) for v in self.est[nm].values()), default=2 * n)
            out[f"est_{nm}_x"] = grid(self.est[nm], w)
            out[f"est_{nm}_sd"] = grid(self.sd[nm], 2 * n)
            if not self.est[nm]:
                self.get_logger().warn(f"no messages from estimator {nm}")
        self.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out, **out)
        print(f"[recorder] saved {self.out}: {len(t)} steps ({t[-1] - t[0]:.1f} s sim), "
              f"{int(np.isfinite(out['z']).sum())} joint samples, {int(np.isnan(th).any(1).sum())} steps without truth", flush=True)


def main() -> None:
    rclpy.init()
    node = Recorder()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    node.save()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
