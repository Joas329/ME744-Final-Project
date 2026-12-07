# ros2 launch ml_ekf_ur5e ur5e.launch.py # MuJoCo UR5e (true plant) + RViz
# ros2 launch ml_ekf_ur5e ur5e.launch.py mode:=chirp seed:=1 rtf:=0.5 # chirp commands, half speed
# ros2 launch ml_ekf_ur5e ur5e.launch.py servo:=nominal # sanity check: ideal PD servos, no friction / payload
#
# needs: export MENAGERIE=~/mujoco_menagerie (the MuJoCo UR5e) and sudo apt install ros-humble-ur-description (RViz meshes)

import os
import xacro
import xml.etree.ElementTree as ET

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

share = Path(get_package_share_directory("ml_ekf_ur5e"))
ur_description = Path(get_package_share_directory("ur_description"))

def launch_setup(context, *args, **kwargs):
    mode = LaunchConfiguration("mode").perform(context)
    seed = int(LaunchConfiguration("seed").perform(context))
    servo = LaunchConfiguration("servo").perform(context)
    rtf = float(LaunchConfiguration("rtf").perform(context))
    duration = float(LaunchConfiguration("duration").perform(context))
    command_params = LaunchConfiguration("command_params").perform(context)
    servo_params = LaunchConfiguration("servo_params").perform(context)
    sim_time = {"use_sim_time": True} # every node follows the clock that the MuJoCo sim publishes

    if not os.environ.get("MENAGERIE"):
        raise RuntimeError("export MENAGERIE=~/mujoco_menagerie (a clone of github.com/google-deepmind/mujoco_menagerie)")

    # the official UR5e URDF + meshes, only for drawing in RViz (the physics is the MuJoCo model)
    desc = xacro.process_file(str(ur_description / "urdf/ur.urdf.xacro"), mappings={"ur_type": "ur5e", "name": "ur5e"}).toxml()
    urdf = ET.fromstring(desc)
    children = {j.find("child").get("link") for j in urdf.findall("joint")}
    root_link = next(l.get("name") for l in urdf.findall("link") if l.get("name") not in children)

    nodes = []

    # ********* #
    # ** Sim ** #
    # ********* #
    # MuJoCo UR5e + 6 true servos + angle sensor + commands. It MAKES /clock, so it runs on the wall clock itself.
    sim = Node(
        package="ml_ekf_ur5e",
        executable="ur5e_sim",
        parameters=[{"mode": mode, "seed": seed, "servo": servo, "rtf": rtf,
                     "duration": duration,
                     "command_params": command_params, "servo_params": servo_params, "use_sim_time": False}],
        output="screen",
    )
    nodes.append(sim)

    # ********** #
    # ** RViz ** #
    # ********** #
    # the true arm: robot_state_publisher on /joint_states (the sim's truth)
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="rsp_truth",
        parameters=[{"robot_description": desc, **sim_time}],
    )
    nodes.append(robot_state_publisher)
    if root_link != "world":
        nodes.append(Node(package="tf2_ros", executable="static_transform_publisher", name="world_to_truth",
                          arguments=["--frame-id", "world", "--child-frame-id", root_link]))

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", str(share / "rviz" / "ur5e.rviz")], # the saved RViz layout: grid + the true arm
        parameters=[sim_time],
    )
    nodes.append(rviz)

    return nodes

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="steps", description="steps | sine | chirp"),
        DeclareLaunchArgument("seed", default_value="0", description="seed for the commands, sensor noise and drop-outs"),
        DeclareLaunchArgument("servo", default_value="true", description="true | nominal (sanity check: plant = filter model)"),
        DeclareLaunchArgument("rtf", default_value="1.0", description="real-time factor of the sim"),
        DeclareLaunchArgument("duration", default_value="0.0", description="sim seconds, then the sim stops (0 = run forever)"),
        DeclareLaunchArgument("command_params", default_value="", description="command overrides, e.g. hold=0.8 or amp=0.5,freq=0.4"),
        DeclareLaunchArgument("servo_params", default_value="", description="true servo overrides, e.g. delay=0.02,tau_stall_scale=0.75"),

        OpaqueFunction(function=launch_setup),
    ])
