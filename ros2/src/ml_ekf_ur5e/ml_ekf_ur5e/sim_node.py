"""Live UR5e plant: the MuJoCo Menagerie UR5e driven by the 6 true servos (same plant as the offline experiment).

It owns the clock: every dt of simulated time it steps MuJoCo 10 x 1 ms and publishes /clock, so every other
node runs with use_sim_time:=true. rtf < 1 slows it down (e.g. on a slow machine), rtf > 1 speeds it up.

    ros2 run ml_ekf_ur5e ur5e_sim --ros-args -p mode:=steps -p seed:=0 -p rtf:=1.0
Pub: /clock
     /joint_states           (sensor_msgs/JointState) TRUE angles and speeds, for robot_state_publisher / the monitor
     /ur5e/angle_meas        (sensor_msgs/JointState) the 20 Hz angle sensor, NaN where a sample was dropped
     /ur5e/target            (sensor_msgs/JointState) every 50 Hz command tick, stamped with the tick time
     /ur5e/torque            (sensor_msgs/JointState, effort) the torque the true servos applied, every dt
Params command_params / servo_params ('k=v,...'): one run's command shape and OOD servo changes (make_dataset).
The estimators only see /ur5e/target and /ur5e/angle_meas, like a real filter.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

from .common import load_config, to_stamp
from .plant import ArmSim, apply_overrides, kv_parse


class SimNode(Node):
    def __init__(self) -> None:
        super().__init__("ur5e_sim")
        # ** Parameters **
        config = self.declare_parameter("config", "").value                  # path to ur5e.json ("" = package default)
        mode = self.declare_parameter("mode", "steps").value                 # steps / sine / chirp
        seed = int(self.declare_parameter("seed", 0).value)                  # command seed
        servo = self.declare_parameter("servo", "true").value                # true or nominal servo law
        rtf = float(self.declare_parameter("rtf", 1.0).value)               # real time factor
        duration = float(self.declare_parameter("duration", 0.0).value)     # 0 = run forever
        command_params = self.declare_parameter("command_params", "").value  # "key=value,..." command overrides
        servo_params = self.declare_parameter("servo_params", "").value      # "key=value,..." servo overrides

        # ** Config and simulator **
        self.cfg = apply_overrides(load_config(config), kv_parse(command_params), kv_parse(servo_params))
        self.joints = self.cfg["model"]["joints"]
        self.sim = ArmSim(self.cfg, mode, seed, servo, duration=max(duration, 3600.0) + 10)
        self.duration = duration
        self.k = 0
        self.per_meas = int(round(1.0 / (self.cfg["sensor"]["rate"] * self.sim.dt)))
        self.tick_i = 0

        # ** Publishers **
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_meas = self.create_publisher(JointState, "/ur5e/angle_meas", 10)
        self.pub_tgt = self.create_publisher(JointState, "/ur5e/target", 50)
        self.pub_tau = self.create_publisher(JointState, "/ur5e/torque", 10)

        # ** Timer **
        self.period = self.sim.dt / rtf
        self.t0 = time.monotonic()
        self.lag_warned = False
        self.create_timer(self.period / 2, self.on_timer)

        msg = f"UR5e sim: {mode} commands, seed {seed}, {servo} servo, rtf {rtf}"
        if command_params:
            msg += f", command {command_params}"
        if servo_params:
            msg += f", servo {servo_params}"
        self.get_logger().info(msg)
        self.publish()

    def js(self, t: float, pos, vel=None) -> JointState:
        m = JointState()
        to_stamp(m.header.stamp, t)
        m.name = list(self.joints)
        m.position = [float(v) for v in pos]
        if vel is not None:
            m.velocity = [float(v) for v in vel]
        return m

    def on_timer(self) -> None:
        due = int((time.monotonic() - self.t0) / self.period)
        if due - self.k > 50 and not self.lag_warned:
            self.get_logger().warn("sim cannot keep up with rtf; lower rtf")
            self.lag_warned = True
        n = 0
        while self.k < due and n < 20:                 # catch up, but never block the executor for long
            self.sim.step()
            self.k += 1
            n += 1
            self.publish()
            if self.duration and self.sim.t >= self.duration:
                self.get_logger().info("duration reached, stopping")
                raise SystemExit

    def publish(self) -> None:
        t = self.sim.t
        r = self.sim.r
        while self.tick_i < len(r.ticks) and r.ticks[self.tick_i] <= t + 1e-9:   # command ticks up to now
            self.pub_tgt.publish(self.js(float(r.ticks[self.tick_i]), r.values[self.tick_i]))
            self.tick_i += 1
        c = Clock()
        to_stamp(c.clock, t)
        self.pub_clock.publish(c)
        q, w = self.sim.state()
        self.pub_js.publish(self.js(t, q, w))
        m = self.js(t, [])
        m.effort = [float(v) for v in self.sim.tau]
        self.pub_tau.publish(m)
        if self.k % self.per_meas == 0:
            self.pub_meas.publish(self.js(t, self.sim.measure()))


def main() -> None:
    rclpy.init()
    node = SimNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
