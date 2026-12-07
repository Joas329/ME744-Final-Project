"""Live estimator for the 6-joint UR5e: runs one filter alongside the sim and publishes its estimate every step.

Same design as ml_ekf/estimator.py (1-DOF). It sees only what a real filter would: the commands
(/ur5e/target) and the sensor (/ur5e/angle_meas), never /joint_states. Step k covers t_k = k dt and is processed
once the sim clock has passed t_k + lag; the estimate is stamped t_k.

    ros2 run ml_ekf_ur5e ur5e_estimator --ros-args -p use_sim_time:=true -p name:=b1aug -p kind:=b1aug
    kinds: b1, b1aug, gru (B3: B1-aug + the GRU from gru_dyn; model default ~/ml_ekf_runs/ur5e_gru/gru.pt),
           s4d (B4: B1-aug + the S4D from gru_dyn --net s4d; model default ~/ml_ekf_runs/ur5e_s4d/s4d.pt),
           adaptive_q (B1-aug + learned q_d per joint; model default ~/ml_ekf_runs/ur5e_adaptive_q/adaptive_q.pt),
           rf (B1-aug + random forest; model default ~/ml_ekf_runs/ur5e_rf/rf.joblib)
Sub: /clock, /ur5e/target, /ur5e/angle_meas
Pub: /estimators/<name>/joint_states  (sensor_msgs/JointState: position = theta, velocity = omega,
                                       effort = d (b1aug only); header.stamp = t_k). Feed it to a
                                       robot_state_publisher with frame_prefix <name>/ to see a ghost arm in RViz.
     /estimators/<name>/std           (std_msgs/Float64MultiArray: [sd_theta x 6, sd_omega x 6])
Defaults for q are the values tuned offline (results/run.log, same on all 5 seeds).
New models plug in through KINDS: anything with predict(r_sub), update(z), x and P.
"""

from __future__ import annotations

import bisect
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .common import from_stamp, load_config, to_stamp
from .live import LiveEKF


def make_b1(cfg, p, z0):
    return LiveEKF(cfg, "b1", p["q_omega"], x0_theta=z0, dt=p["dt"])


def make_b1aug(cfg, p, z0):
    return LiveEKF(cfg, "b1aug", p["q_omega_aug"], p["q_d"], x0_theta=z0, dt=p["dt"])


def make_gru(cfg, p, z0):
    """B3: B1-aug + the trained GRU (gru_dyn.py). q_omega and q_d come from the model file."""
    from .gru_dyn import load_b3
    return load_b3(p["model"] or "~/ml_ekf_runs/ur5e_gru/gru.pt", cfg, z0, dt=p["dt"])


def make_s4d(cfg, p, z0):
    """B4: B1-aug + the trained S4D (gru_dyn.py --net s4d). Same filter as B3, only the network differs."""
    from .gru_dyn import load_b3
    return load_b3(p["model"] or "~/ml_ekf_runs/ur5e_s4d/s4d.pt", cfg, z0, dt=p["dt"])


def make_adaptive_q(cfg, p, z0):
    """Adaptive-Q: B1-aug with a learned q_d per joint (adaptive_q.py). q_omega, q_d and scale come from the model file."""
    from .adaptive_q import load_adaptive_q
    return load_adaptive_q(p["model"] or "~/ml_ekf_runs/ur5e_adaptive_q/adaptive_q.pt", cfg, z0, dt=p["dt"])


def make_rf(cfg, p, z0):
    """RF-EKF: B1-aug + the random forest from rf.py. q and the noise bins come from the model file."""
    from .rf import load_rf
    return load_rf(p["model"] or "~/ml_ekf_runs/ur5e_rf/rf.joblib", cfg, z0, dt=p["dt"])


KINDS = {"b1": make_b1, "b1aug": make_b1aug, "gru": make_gru, "s4d": make_s4d, "adaptive_q": make_adaptive_q, "rf": make_rf}


class Estimator(Node):
    def __init__(self) -> None:
        super().__init__("ur5e_estimator")
        defaults = {"config": "", "name": "b1", "kind": "b1", "dt": 0.01, "n_sub": 10, "lag": 0.03,
                    "q_omega": 1.78e4, "q_omega_aug": 100.0, "q_d": 3.16e6,
                    "model": ""}
        self.p = {k: self.declare_parameter(k, v).value for k, v in defaults.items()}
        if self.p["kind"] not in KINDS:
            raise ValueError(f"unknown kind {self.p['kind']!r}; known: {sorted(KINDS)}")
        self.cfg = load_config(self.p["config"])
        self.joints = self.cfg["model"]["joints"]
        self.n = len(self.joints)
        self.dt, self.n_sub, self.lag = self.p["dt"], int(self.p["n_sub"]), self.p["lag"]
        self.filter = None
        self.k = 0
        self.tg: list[float] = []                 # command tick stamps and values
        self.rg: list[np.ndarray] = []
        self.zs: dict[int, np.ndarray] = {}
        self.cpu, self.steps, self.behind_warned = 0.0, 0, False
        self.now = 0.0                            # latest sim time seen on /clock
        self.missing_cmd = 0                      # steps that had no command for their time (should stay 0)
        name = self.p["name"]
        self.pub = self.create_publisher(JointState, f"/estimators/{name}/joint_states", 50)
        self.pub_sd = self.create_publisher(Float64MultiArray, f"/estimators/{name}/std", 50)
        # deep queues: if the filter is busy for a while (torch warming up, a CPU spike), no command or sample is lost
        # 20000 commands = 400 s at 50 Hz, 10000 samples = 500 s at 20 Hz: a filter that falls behind gets late,
        # but never loses the commands it still needs (losing them made it predict with future targets and diverge)
        self.create_subscription(JointState, "/ur5e/target", self.on_target, 20000)
        self.create_subscription(JointState, "/ur5e/angle_meas", self.on_meas, 10000)
        self.create_subscription(Clock, "/clock", self.on_clock, 100)
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"estimator {name} ({self.p['kind']}): " + (
            f"model {self.p['model']}" if self.p["kind"] in ("gru", "s4d", "adaptive_q", "rf") else
            f"q_omega {self.p['q_omega_aug']}, q_d {self.p['q_d']}" if self.p["kind"] == "b1aug" else f"q_omega {self.p['q_omega']}"))

    def ordered(self, m: JointState) -> np.ndarray:
        idx = {nm: i for i, nm in enumerate(m.name)}
        return np.array([m.position[idx[j]] for j in self.joints], float)

    def on_target(self, m: JointState) -> None:
        t = from_stamp(m.header.stamp)
        if self.tg and t <= self.tg[-1]:          # sim restarted (time went back): start over
            self.get_logger().warn("sim time went backwards: restarting the filter (is an old sim still running?)")
            self.tg, self.rg, self.filter, self.zs = [], [], None, {}
        self.tg.append(t)
        self.rg.append(self.ordered(m))

    def r_at(self, t: float) -> np.ndarray:
        i = bisect.bisect_right(self.tg, t + 1e-9) - 1
        if i < 0:
            self.missing_cmd += 1                 # the command for this time was lost: the step uses a later one
        return self.rg[max(i, 0)]

    def on_meas(self, m: JointState) -> None:
        z = self.ordered(m)
        k = int(round(from_stamp(m.header.stamp) / self.dt))
        if self.filter is None:
            if not self.tg or not np.isfinite(z).all():
                return                            # wait for the first command and a full sample
            self.filter = KINDS[self.p["kind"]](self.cfg, self.p, z)
            self.k = k
            self.publish(k)
        elif k > self.k:
            self.zs[k] = z

    def on_clock(self, m: Clock) -> None:
        if self.filter is None:
            return
        now = from_stamp(m.clock)
        self.now = now
        n_done = 0
        while (self.k + 1) * self.dt + self.lag <= now and n_done < 10:   # catch up in slices, so the
            n_done += 1                                                    # command/sample callbacks keep running
            c0 = time.perf_counter()
            t0 = self.k * self.dt
            self.filter.predict(np.stack([self.r_at(t0 + j * self.dt / self.n_sub) for j in range(self.n_sub)]))
            self.k += 1
            z = self.zs.pop(self.k, None)
            if z is not None:
                self.filter.update(z)
            self.cpu += time.perf_counter() - c0
            self.steps += 1
            self.publish(self.k)
        if now - (self.k * self.dt + self.lag) > 0.5 and not self.behind_warned:
            self.get_logger().warn("filter is falling behind the sim clock; run the sim with a lower rtf")
            self.behind_warned = True
        # drop commands the filter no longer needs. Relative to the FILTER's time, not the clock: a filter that
        # falls behind (e.g. torch warming up) must still find the commands of the steps it has not done yet
        while len(self.tg) > 2 and self.tg[1] < self.k * self.dt - 1.0:
            self.tg.pop(0)
            self.rg.pop(0)

    def publish(self, k: int) -> None:
        x, P, n = self.filter.x, self.filter.P, self.n
        msg = JointState()
        to_stamp(msg.header.stamp, k * self.dt)
        msg.name = list(self.joints)
        msg.position = [float(v) for v in x[:n]]
        msg.velocity = [float(v) for v in x[n:2 * n]]
        msg.effort = [float(v) for v in x[2 * n:3 * n]]
        self.pub.publish(msg)
        self.pub_sd.publish(Float64MultiArray(data=[float(v) for v in np.sqrt(np.diag(P)[:2 * n])]))

    def report(self) -> None:
        if self.steps:
            lag = self.now - self.k * self.dt
            self.get_logger().info(f"{self.p['name']}: {1e3 * self.cpu / self.steps:.2f} ms per 10 ms step, {lag:.2f} s behind the sim"
                                   + (f" ({self.filter.resets} filter restarts)" if self.filter is not None and self.filter.resets else "")
                                   + (f" ({self.missing_cmd} steps without their command!)" if self.missing_cmd else ""))
            if lag > 2.0:
                self.get_logger().warn(f"{self.p['name']} is {lag:.1f} s behind: too many filters for this CPU, "
                                       "run the sim slower (rtf:=0.5) or with fewer estimators")
            self.cpu, self.steps = 0.0, 0


def main() -> None:
    rclpy.init()
    node = Estimator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
