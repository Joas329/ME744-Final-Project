# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Joaquin Philco <joaquinphilco@hotmail.com>

# Monitor: compares every live estimator with the Gazebo truth and publishes its error, for PlotJuggler.
# ros2 run ml_ekf monitor --ros-args -p use_sim_time:=true
#
# Sub: /joint_states                  truth from Gazebo (angle, speed)
#      /estimators/<name>/state       each estimator (stamped t_k)
# Pub: /estimators/<name>/error       sensor_msgs/JointState, one number per name, stamped t_k:
#        angle_deg              estimate - truth [deg]        (signed, every 10 ms step)
#        speed                  estimate - truth [rad/s]
#        angle_deg_smooth       running RMS of the angle error over the last few seconds [deg]
#        speed_smooth           running RMS of the speed error [rad/s]
#        angle_deg_since_start  RMS since start [deg]   (= the "since start" number printed below)
#        speed_since_start      RMS since start [rad/s]
# Every `period` s it prints, per filter, the angle / speed RMSE since start.
# PlotJuggler: /estimators/<name>/error/angle_deg_since_start/position for every filter on one plot.

import bisect
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

def stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

class Monitor(Node):
    def __init__(self) -> None:
        super().__init__("monitor")

        # ** Parameters **
        self.smooth = float(self.declare_parameter("smooth", 3.0).value) # time constant of the smoothed errors [s]
        self.skip = float(self.declare_parameter("skip", 1.0).value) # ignore the first seconds (filter start-up), like score()
        period = float(self.declare_parameter("period", 5.0).value) # seconds between printed tables

        # Every estimator kind; one that is not running just never publishes, and is left out of the table
        self.names = ["b1", "b1aug", "gru", "s4d", "adaptive_q", "rf"]

        # ** Truth history (Gazebo is not on the 10 ms grid, so it is interpolated at each estimate's time) **
        self.t_true = [] # sim times
        self.th_true = [] # angle [rad]
        self.om_true = [] # speed [rad/s]

        # ** Running errors per filter **
        self.t_first = None # time of the first estimate (for skip)
        self.ms = {} # smoothed mean squares [angle, speed]
        self.sums = {} # since start: [count, sum angle^2, sum speed^2]
        self.t_last = {} # last estimate time, to get the step for the smoothing
        for n in self.names:
            self.ms[n] = None
            self.sums[n] = [0, 0.0, 0.0]
            self.t_last[n] = None

        # ** Publishers **
        self.pubs = {}
        self.pubs["b1"] = self.create_publisher(JointState, "/estimators/b1/error", 50)
        self.pubs["b1aug"] = self.create_publisher(JointState, "/estimators/b1aug/error", 50)
        self.pubs["gru"] = self.create_publisher(JointState, "/estimators/gru/error", 50)
        self.pubs["s4d"] = self.create_publisher(JointState, "/estimators/s4d/error", 50)
        self.pubs["adaptive_q"] = self.create_publisher(JointState, "/estimators/adaptive_q/error", 50)
        self.pubs["rf"] = self.create_publisher(JointState, "/estimators/rf/error", 50)

        # ** Subscriptions **
        self.create_subscription(JointState, "/joint_states", self.on_truth, 100) # Gazebo truth
        self.create_subscription(JointState, "/estimators/b1/state", lambda m: self.on_estimate("b1", m), 50)
        self.create_subscription(JointState, "/estimators/b1aug/state", lambda m: self.on_estimate("b1aug", m), 50)
        self.create_subscription(JointState, "/estimators/gru/state", lambda m: self.on_estimate("gru", m), 50)
        self.create_subscription(JointState, "/estimators/s4d/state", lambda m: self.on_estimate("s4d", m), 50)
        self.create_subscription(JointState, "/estimators/adaptive_q/state", lambda m: self.on_estimate("adaptive_q", m), 50)
        self.create_subscription(JointState, "/estimators/rf/state", lambda m: self.on_estimate("rf", m), 50)

        self.create_timer(period, self.report)
        self.get_logger().info("monitor: every estimator on /estimators/<name>/state vs /joint_states")

    def on_truth(self, m: JointState) -> None:
        if "servo_joint" not in m.name:
            return
        i = m.name.index("servo_joint")
        t = stamp(m)

        if self.t_true and t < self.t_true[-1] - 1.0: # sim restarted: start over
            self.t_true, self.th_true, self.om_true = [], [], []
            self.t_first = None
            for n in self.names:
                self.ms[n], self.sums[n], self.t_last[n] = None, [0, 0.0, 0.0], None

        self.t_true.append(t)
        self.th_true.append(m.position[i])
        self.om_true.append(m.velocity[i] if m.velocity else float("nan"))

        if len(self.t_true) > 5000: # keep the last few seconds only
            del self.t_true[:1000], self.th_true[:1000], self.om_true[:1000]

    def truth_at(self, t: float):
        # Linear interpolation of the truth at time t, or None if t is outside what we have
        j = bisect.bisect_left(self.t_true, t)
        if j == 0 or j >= len(self.t_true):
            return None
        t0, t1 = self.t_true[j - 1], self.t_true[j]
        w = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        th = self.th_true[j - 1] + w * (self.th_true[j] - self.th_true[j - 1])
        om = self.om_true[j - 1] + w * (self.om_true[j] - self.om_true[j - 1])
        return th, om

    def on_estimate(self, name: str, m: JointState) -> None:
        t = stamp(m)
        truth = self.truth_at(t)
        if truth is None or not m.position or not m.velocity:
            return

        e_th = math.degrees(m.position[0] - truth[0]) # angle error [deg]
        e_om = m.velocity[0] - truth[1] # speed error [rad/s]

        if self.t_first is None:
            self.t_first = t

        # Smoothed and since-start RMS (after the start-up skip)
        smooth_th, smooth_om = float("nan"), float("nan")
        cum_th, cum_om = float("nan"), float("nan")
        if t - self.t_first >= self.skip:
            dt = 0.01 if self.t_last[name] is None else max(t - self.t_last[name], 0.0)
            a = 1.0 - math.exp(-dt / self.smooth) # exponential moving average weight
            if self.ms[name] is None:
                self.ms[name] = [e_th ** 2, e_om ** 2]
            else:
                self.ms[name][0] += a * (e_th ** 2 - self.ms[name][0])
                self.ms[name][1] += a * (e_om ** 2 - self.ms[name][1])
            smooth_th, smooth_om = math.sqrt(self.ms[name][0]), math.sqrt(self.ms[name][1])

            s = self.sums[name]
            s[0] += 1
            s[1] += e_th ** 2
            s[2] += e_om ** 2
            cum_th, cum_om = math.sqrt(s[1] / s[0]), math.sqrt(s[2] / s[0])
        self.t_last[name] = t

        out = JointState(header=m.header)
        out.name = ["angle_deg", "speed", "angle_deg_smooth", "speed_smooth", "angle_deg_since_start", "speed_since_start"]
        out.position = [e_th, e_om, smooth_th, smooth_om, cum_th, cum_om]
        self.pubs[name].publish(out)

    def report(self) -> None:
        lines = []
        for n in self.names:
            s = self.sums[n]
            if s[0] == 0:
                continue
            lines.append(f"{n:>11}  angle RMSE {math.sqrt(s[1] / s[0]):6.3f} deg   speed RMSE {math.sqrt(s[2] / s[0]):6.3f} rad/s   ({s[0]} steps)")
        if lines:
            self.get_logger().info("since start:\n" + "\n".join(lines))

def main():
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
