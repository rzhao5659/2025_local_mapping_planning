import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # File paths
    pkg_share_dir = get_package_share_directory("local_mapping")
    rviz_config_dir = os.path.join(pkg_share_dir, "rviz", "map_visualization.rviz")
    elevation_mapping_config_dir = os.path.join(
        pkg_share_dir, "config", "elevation_mapping_parameters.yaml"
    )
    grid_map_filter_chain_config_dir = os.path.join(
        pkg_share_dir, "config", "grid_map_filter_chain.yaml"
    )

    # Launch Configurations:
    log_level = LaunchConfiguration("log_level")
    log_level_arg = DeclareLaunchArgument(
        "log_level",
        default_value=["info"],
        description="Logging level for elevation_map node",
    )

    rviz = LaunchConfiguration("rviz")
    rviz_arg = DeclareLaunchArgument(
        "rviz",
        default_value="false",
        description="Open RVIZ to display",
    )

    # Nodes:
    # elevation_map_node takes in zed pointclouds and outputs an elevation map.
    elevation_map_node = LifecycleNode(
        package="elevation_mapping",
        executable="elevation_mapping",
        name="elevation_mapping",
        namespace="",
        output="screen",
        parameters=[elevation_mapping_config_dir],
        arguments=["--ros-args", "--log-level", ["elevation_mapping:=", log_level]],
    )
    # grid_map_filter_chain node takes in elevation map and outputs a filtered map with layers
    # "elevation_inpainted" and "aggregate_risk".
    # This is the map that planners will use.
    grid_map_filter_chain_node = LifecycleNode(
        package="local_mapping",
        executable="grid_map_filter_chain",
        name="grid_map_filter_chain",
        namespace="",
        output="screen",
        parameters=[grid_map_filter_chain_config_dir],
    )

    configure_mapping = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=lambda action: action.name == "elevation_mapping",
            transition_id=Transition.TRANSITION_CONFIGURE,
        )
    )

    activate_mapping = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=lambda action: action.name == "elevation_mapping",
            transition_id=Transition.TRANSITION_ACTIVATE,
        )
    )

    configure_filters = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=lambda action: action.name == "grid_map_filter_chain",
            transition_id=Transition.TRANSITION_CONFIGURE,
        )
    )

    activate_filters = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=lambda action: action.name == "grid_map_filter_chain",
            transition_id=Transition.TRANSITION_ACTIVATE,
        )
    )

    # rviz node for visualization
    rviz2_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config_dir],
        output="screen",
        condition=IfCondition(rviz),
    )

    # Launch Description
    ld = LaunchDescription()
    ld.add_action(log_level_arg)
    ld.add_action(rviz_arg)
    ld.add_action(grid_map_filter_chain_node)
    ld.add_action(elevation_map_node)
    ld.add_action(configure_mapping)
    ld.add_action(activate_mapping)
    ld.add_action(configure_filters)
    ld.add_action(activate_filters)
    ld.add_action(rviz2_node)

    return ld
