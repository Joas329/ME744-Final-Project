"""Live error monitor: compares each estimator with the truth and prints running RMSE (for the demo).

    ros2 run ml_ekf_ur5e ur5e_monitor --ros-args -p use_sim_time:=true -p estimators:=b1,b1aug
Sub: /joint_states (truth), /estimators/<name>/joint_states
Pub: /estimators/<name>/error        (sensor_msgs/JointState: position = angle error [deg], velocity = speed error
                                      [rad/s] per joint, stamped like the estimate)
     /estimators/<name>/error_total  (sensor_msgs/JointState, one number each, for PlotJuggler:
                                      position[0] angle_rms_deg = RMS of the 6 angle errors [deg]
                                      position[1] speed_rms     = RMS of the 6 speed errors [rad/s]
                                      position[2] ee_mm         = end-effector (tool flange) position error [mm]
                                      position[3] angle_rms_smooth      running RMS of angle_rms_deg (`smooth` s)
                                      position[4] ee_mm_smooth          running RMS of ee_mm (`smooth` s)
                                      position[5] angle_rms_since_start RMS since start = printed "total"
                                      position[6] ee_mm_since_start     RMS since start = printed "ee")
                                      the smoothed / since-start ones start after `skip` s
Every `period` seconds it logs, per filter, the angle and speed RMSE over the last `window` seconds and since start,
per joint and in total (all joints + end effector).
The end-effector error uses forward kinematics of the same MuJoCo model (site `ee_site`) on the true and the
estimated angles, so it weights each joint by how much it actually moves the tool.
"""

from __future__ import annotations

import os
from collections import deque

import mujoco
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .common import from_stamp, load_config


class Monitor(Node):
    def __init__(self) -> None:
        super().__init__("ur5e_monitor")
        # ** Parameters **
        config = self.declare_parameter("config", "").value               # path to ur5e.json ("" = package default)
        estimators = self.declare_parameter("estimators", "b1,b1aug").value  # filters to compare
        period = float(self.declare_parameter("period", 5.0).value)       # seconds between printed tables
        self.window = float(self.declare_parameter("window", 10.0).value) # "last N s" window [s]
        self.skip = float(self.declare_parameter("skip", 3.0).value)      # ignore each filter's first seconds (start-up)
        self.smooth = float(self.declare_parameter("smooth", 3.0).value)  # time constant of the smoothed errors [s]
        ee_site = self.declare_parameter("ee_site", "attachment_site").value  # MJCF site used as the end effector
        self.names = [s.strip() for s in estimators.split(",") if s.strip()]

        # ** Forward kinematics (MuJoCo, kinematics only) **
        cfg = load_config(config)
        self.mj = mujoco.MjModel.from_xml_path(os.path.expandvars(cfg["model"]["mjcf"]))
        self.mj_data = mujoco.MjData(self.mj)
        self.qadr = np.array([self.mj.jnt_qposadr[self.mj.joint(j).id] for j in cfg["model"]["joints"]])
        self.site = self.mj.site(ee_site).id
        self.cfg_joints = list(cfg["model"]["joints"])

        self.truth: dict[int, tuple] = {}
        self.k_last = 0                           # newest truth step
        self.order = None
        self.err = {n: deque() for n in self.names}
        self.ms = {n: None for n in self.names}   # smoothed mean squares [angle, ee] per filter
        self.tot = {n: [0, np.zeros(6), np.zeros(6), 0.0] for n in self.names}   # count, sum eq^2, sum ew^2, sum ee^2
        self.t_first = {n: None for n in self.names}   # each filter's own first estimate (they start at different times)
        self.pubs = {n: self.create_publisher(JointState, f"/estimators/{n}/error", 50) for n in self.names}
        self.pubs_total = {n: self.create_publisher(JointState, f"/estimators/{n}/error_total", 50) for n in self.names}
        self.create_subscription(JointState, "/joint_states", self.on_truth, 1000)
        for n in self.names:
            self.create_subscription(JointState, f"/estimators/{n}/joint_states", lambda m, n=n: self.on_est(n, m), 100)
        self.create_timer(period, self.report)

    def ee(self, q: np.ndarray) -> np.ndarray:
        """End-effector position [m] for joint angles q (in config joint order)."""
        self.mj_data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.mj, self.mj_data)
        return self.mj_data.site_xpos[self.site].copy()

    def on_truth(self, m: JointState) -> None:
        k = int(round(from_stamp(m.header.stamp) * 100))
        if self.order is None:
            self.order = list(m.name)
        if self.truth and k < self.k_last - 100:          # sim restarted
            self.truth.clear()
            for n in self.names:
                self.t_first[n], self.ms[n], self.tot[n] = None, None, [0, np.zeros(6), np.zeros(6), 0.0]
                self.err[n].clear()
        self.truth[k] = (np.array(m.position), np.array(m.velocity))
        self.k_last = k
        if k % 100 == 0:                                   # once a second: keep 60 s, so a late filter is still scored
            for old in [kk for kk in self.truth if kk < k - 6000]:
                del self.truth[old]

    def on_est(self, name: str, m: JointState) -> None:
        t = from_stamp(m.header.stamp)
        tr = self.truth.get(int(round(t * 100)))
        if tr is None or self.order is None:
            return
        idx = {nm: i for i, nm in enumerate(m.name)}
        ix = [idx[j] for j in self.order]
        eq = np.degrees(np.array(m.position)[ix] - tr[0])
        ew = np.array(m.velocity)[ix] - tr[1]
        out = JointState(header=m.header, name=self.order, position=list(map(float, eq)), velocity=list(map(float, ew)))
        self.pubs[name].publish(out)

        # ** Totals: RMS over the 6 joints + end-effector distance **
        q_true = np.zeros(len(self.cfg_joints))
        q_est = np.zeros(len(self.cfg_joints))
        for i, j in enumerate(self.cfg_joints):
            q_true[i] = tr[0][self.order.index(j)]
            q_est[i] = m.position[idx[j]]
        ee_mm = 1000.0 * float(np.linalg.norm(self.ee(q_est) - self.ee(q_true)))
        angle_rms = float(np.sqrt(np.mean(eq ** 2)))
        speed_rms = float(np.sqrt(np.mean(ew ** 2)))
        if self.t_first[name] is None:
            self.t_first[name] = t
        if t - self.t_first[name] < self.skip:
            return
        d = self.err[name]
        d.append((t, eq, ew, ee_mm))
        while d and d[0][0] < t - self.window:
            d.popleft()
        s = self.tot[name]
        s[0] += 1
        s[1] += eq ** 2
        s[2] += ew ** 2
        s[3] += ee_mm ** 2

        # ** Smoothed errors, so the filters can be told apart in a plot **
        # running RMS = sqrt of an exponential moving average of the squared error (time constant `smooth` s)
        a = 1.0 - np.exp(-0.01 / self.smooth)
        ms = self.ms[name]
        if ms is None:
            ms = np.array([angle_rms ** 2, ee_mm ** 2])
        ms = ms + a * (np.array([angle_rms ** 2, ee_mm ** 2]) - ms)
        self.ms[name] = ms
        angle_cum = float(np.sqrt(np.mean(s[1] / s[0])))     # since start, same as the printed "total"
        ee_cum = float(np.sqrt(s[3] / s[0]))
        tot = JointState(header=m.header,
                         name=["angle_rms_deg", "speed_rms", "ee_mm",
                               "angle_rms_smooth", "ee_mm_smooth", "angle_rms_since_start", "ee_mm_since_start"],
                         position=[angle_rms, speed_rms, ee_mm,
                                   float(np.sqrt(ms[0])), float(np.sqrt(ms[1])), angle_cum, ee_cum])
        self.pubs_total[name].publish(tot)

    def report(self) -> None:
        lines = []
        for n in self.names:
            d, s = self.err[n], self.tot[n]
            if not d:
                continue
            eq = np.sqrt(np.mean([e[1] ** 2 for e in d], 0))
            ew = np.sqrt(np.mean([e[2] ** 2 for e in d], 0))
            ee = np.sqrt(np.mean([e[3] ** 2 for e in d]))
            eq_all, ew_all = np.sqrt(s[1] / s[0]), np.sqrt(s[2] / s[0])
            lines.append(f"{n:>8} last {self.window:.0f} s  angle RMSE [deg] " + " ".join(f"{v:5.2f}" for v in eq)
                         + "  speed [rad/s] " + " ".join(f"{v:5.2f}" for v in ew)
                         + f"  | total {np.sqrt(np.mean(eq ** 2)):5.2f} deg, ee {ee:6.1f} mm")
            lines.append(f"{'':>8} since start  angle RMSE [deg] " + " ".join(f"{v:5.2f}" for v in eq_all)
                         + "  speed [rad/s] " + " ".join(f"{v:5.2f}" for v in ew_all)
                         + f"  | total {np.sqrt(np.mean(eq_all ** 2)):5.2f} deg, ee {np.sqrt(s[3] / s[0]):6.1f} mm")
        if lines:
            self.get_logger().info("per joint J1..J6\n" + "\n".join(lines))


def main() -> None:
    rclpy.init()
    node = Monitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
