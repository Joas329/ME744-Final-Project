# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Joaquin Philco <joaquinphilco@hotmail.com>

# ros2 launch ml_ekf display.launch.py # RViz + joint slider (no physics)
# ros2 launch ml_ekf display.launch.py gazebo:=true # Gazebo + RViz; Gazebo publishes the joint state

import os
import xacro

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.parameter_descriptions import ParameterValue
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown

share = Path(get_package_share_directory("ml_ekf"))

def kv(text):
    # "a=1,b=0.5,mode=steps" -> {"a": 1.0, "b": 0.5, "mode": "steps"}: extra node parameters from one launch argument
    out = {}
    for item in filter(None, (t.strip() for t in text.split(","))):
        k, v = item.split("=", 1)
        try:
            v = float(v) # numbers as float: the servo and command nodes declare all their numbers as floats
        except ValueError:
            pass
        out[k.strip()] = v
    return out

def launch_setup(context, *args, **kwargs):
    gazebo = LaunchConfiguration("gazebo").perform(context) == "true"
    world = LaunchConfiguration("world").perform(context)
    world_name = LaunchConfiguration("world_name").perform(context)
    servo = LaunchConfiguration("servo").perform(context)
    command = LaunchConfiguration("command").perform(context)
    record = LaunchConfiguration("record").perform(context)
    duration = float(LaunchConfiguration("duration").perform(context))
    seed = int(LaunchConfiguration("seed").perform(context))
    headless = LaunchConfiguration("headless").perform(context) == "true"
    rtf = LaunchConfiguration("rtf").perform(context)
    servo_params = kv(LaunchConfiguration("servo_params").perform(context))
    command_params = kv(LaunchConfiguration("command_params").perform(context))
    estimators = [n.strip() for n in LaunchConfiguration("estimators").perform(context).split(",") if n.strip()]
    sim_time = {"use_sim_time": gazebo} # in Gazebo every node must follow the simulation clock

    # sim:=true adds the fixed joint to the world and the Gazebo plugins (servo_arm.gazebo.xacro)
    desc = ParameterValue(Command(["xacro ", str(share / "description/servo_arm.urdf.xacro"), f" sim:={'true' if gazebo else 'false'}"]), value_type=str)

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": desc, **sim_time}],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", str(share / "config/display.rviz")],
        parameters=[sim_time],
    )

    if not gazebo:
        # without physics, the slider is the only source of /joint_states
        joint_state_publisher_gui = Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui")
        return [robot_state_publisher, joint_state_publisher_gui, rviz]

    # ************ #
    # ** Gazebo ** #
    # ************ #
    out = Path.home() / ".ros" / "ml_ekf_world.sdf"
    out.write_text(xacro.process_file(world, mappings={"rtf": rtf}).toxml())
    world = str(out)

    res = str(share.parent)
    env = [SetEnvironmentVariable(v, os.pathsep.join(filter(None, [res, os.environ.get(v, "")])))
           for v in ("IGN_GAZEBO_RESOURCE_PATH", "GZ_SIM_RESOURCE_PATH")]

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("ros_gz_sim")) / "launch/gz_sim.launch.py")),
        launch_arguments={"gz_args": f"-r {'-s ' if headless else ''}{world}"}.items(), # -s: server only, no GUI
    )

    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-world", world_name, "-name", "servo_arm", "-topic", "robot_description"],
        output="screen",
    )

    # Gazebo <-> ROS topics. Direction: "[" = Gazebo to ROS, "]" = ROS to Gazebo
    joint_state = f"/world/{world_name}/model/servo_arm/joint_state"
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
            f"{joint_state}@sensor_msgs/msg/JointState[ignition.msgs.Model",
            "/model/servo_arm/joint/servo_joint/cmd_force@std_msgs/msg/Float64]ignition.msgs.Double",
            "/rig/camera/image@sensor_msgs/msg/Image[ignition.msgs.Image",
        ],
        remappings=[
            (joint_state, "/joint_states"), # robot_state_publisher listens here
            ("/model/servo_arm/joint/servo_joint/cmd_force", "/servo/torque"), # publish a torque [N m] here
        ],
        parameters=[sim_time],
        output="screen",
    )

    # servo: target angle -> motor torque. "true" = the hidden real-servo electronics, "nominal" = ideal PD
    nodes = []

    true_servo = Node(package="ml_ekf", executable="true_servo", parameters=[{**servo_params, **sim_time}], output="screen")
    nominal_servo = Node(package="ml_ekf", executable="nominal_servo", parameters=[sim_time], output="screen")

    if servo in ("true", "nominal"):
        if servo == "true":
            nodes.append(true_servo)
        elif servo == "nominal":
            nodes.append(nominal_servo)

    if command != "none":
        nodes.append(Node(package="ml_ekf", executable="servo_command", parameters=[{"mode": command, "seed": seed, **command_params, **sim_time}], output="screen"))

    # ****************** #
    # ** Angle sensor ** #
    # ****************** #
    # its own seed, so the sensor noise is not tied to the command sequence
    angle_sensor = Node(package="ml_ekf", executable="angle_sensor", parameters=[{"seed": seed + 100000, **sim_time}], output="screen")

    # **************** #
    # ** Estimators ** #
    # **************** #
    # one live filter per name, each on /estimators/<name>/state; the name is also the kind (b1, b1aug, gru, s4d, adaptive_q, rf)
    for n in estimators:
        nodes.append(Node(package="ml_ekf", executable="estimator", name=f"estimator_{n}", output="screen", parameters=[{"name": n, "kind": n, "q_omega": 562.0, "q_omega_aug": 10.0, "q_d": 3.16e5, **sim_time}]))  # tuned B1 / B1-aug values (eval_ekf); gru and s4d take theirs from the model file

    # ************* #
    # ** Monitor ** #
    # ************* #
    # error of every filter vs the Gazebo truth on /estimators/<name>/error (for PlotJuggler), RMSE printed every 5 s
    if estimators:
        nodes.append(Node(package="ml_ekf", executable="monitor", output="screen", parameters=[sim_time]))

    # ******************* #
    # ** Data Recorder ** #
    # ******************* #
    if record:
        recorder = Node(package="ml_ekf", executable="recorder", output="screen", parameters=[{"out": record, "duration": duration, "estimators": ",".join(estimators), **sim_time}])
        nodes.append(recorder)
        # when the recorder has saved its run, shut the whole launch down (Gazebo included)
        nodes.append(RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=[EmitEvent(event=Shutdown(reason="recording finished"))])))

    return [*env, gz_sim, robot_state_publisher, spawn, bridge, *([] if headless else [rviz]), *nodes, angle_sensor]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gazebo", default_value="false", description="true: simulate in Gazebo"),
        DeclareLaunchArgument("world", default_value=str(share / "description/rig.sdf.xacro"), description="world file"),
        DeclareLaunchArgument("world_name", default_value="rig", description="the <world name> inside that file"),
        DeclareLaunchArgument("servo", default_value="true", description="true | nominal | none"),
        DeclareLaunchArgument("command", default_value="none", description="steps | sine | chirp | none"),
        DeclareLaunchArgument("record", default_value="", description="path of the .npz to log to ('' = no recording)"),
        DeclareLaunchArgument("estimators", default_value="", description="live filters to run, comma-separated (e.g. b1)"),
        DeclareLaunchArgument("duration", default_value="30.0", description="recorder: sim seconds to log (0 = until Ctrl+C)"),
        DeclareLaunchArgument("seed", default_value="0", description="seed for the command sequence (sensor noise uses seed + 100000)"),
        DeclareLaunchArgument("headless", default_value="false", description="true: no Gazebo GUI and no RViz (batch recording)"),
        DeclareLaunchArgument("rtf", default_value="0.5", description="Gazebo real-time factor target"),
        DeclareLaunchArgument("servo_params", default_value="", description="true_servo overrides, e.g. delay=0.03,tau_stall=0.7"),
        DeclareLaunchArgument("command_params", default_value="", description="servo_command overrides, e.g. amp=0.8,freq=1.2"),

        OpaqueFunction(function=launch_setup),
    ])
