import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_share_dir = get_package_share_directory("local_mapping")

    # Declare launch configuration variables that can access the launch arguments values
    filters_config_file = LaunchConfiguration("filters_config")
    rviz_config_file = LaunchConfiguration("rviz_config")
    test_config_file = LaunchConfiguration("test_config")
    image_name = LaunchConfiguration("img")

    # Declare launch arguments
    declare_filters_config_file_cmd = DeclareLaunchArgument(
        "filters_config",
        default_value=os.path.join(pkg_share_dir, "config", "grid_map_filter_chain.yaml"),
        description="Full path to the filter chain config file to use",
    )
    declare_rviz_config_file_cmd = DeclareLaunchArgument(
        "rviz_config",
        default_value=os.path.join(pkg_share_dir, "rviz", "map_visualization.rviz"),
        description="Full path to the RVIZ config file to use",
    )
    declare_image_name_cmd = DeclareLaunchArgument(
        "img",
        default_value="generated_terrain.png",
        description="image file name inside <pkg>/data/",
    )
    declare_test_config_cmd = DeclareLaunchArgument(
        "test_config",
        default_value=os.path.join(pkg_share_dir, "config", "test_filter_chain.yaml"),
        description="Full path to test_filter yaml",
    )

    # Declare node actions
    grid_map_filter_demo_node = Node(
        package="local_mapping",
        executable="grid_map_filter_chain",
        name="grid_map_filter_chain",
        output="screen",
        parameters=[filters_config_file],
    )

    image_publisher_node = Node(
        package="grid_map_demos",
        executable="image_publisher.py",
        name="image_publisher",
        output="screen",
        parameters=[
            {
                "image_path": PathJoinSubstitution([pkg_share_dir, "data", image_name]),
                "topic": "image",
            }
        ],
    )

    image_to_gridmap_demo_node = Node(
        package="grid_map_demos",
        executable="image_to_gridmap_demo",
        name="image_to_gridmap",
        output="screen",
        parameters=[test_config_file],
    )

    gridmap_visualization_node = Node(
        package="grid_map_visualization",
        executable="grid_map_visualization",
        name="grid_map_visualization",
        output="screen",
        parameters=[test_config_file],
    )

    rviz2_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config_file],
    )

    # Create the launch description and populate
    ld = LaunchDescription()

    # Add launch arguments to the launch description
    ld.add_action(declare_filters_config_file_cmd)
    ld.add_action(declare_rviz_config_file_cmd)
    ld.add_action(declare_image_name_cmd)
    ld.add_action(declare_test_config_cmd)

    # Add node actions to the launch description
    ld.add_action(grid_map_filter_demo_node)
    ld.add_action(image_publisher_node)
    ld.add_action(image_to_gridmap_demo_node)
    ld.add_action(rviz2_node)
    ld.add_action(gridmap_visualization_node)

    return ld
