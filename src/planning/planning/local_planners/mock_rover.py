import cv2
import jax.numpy as jnp
import numpy as np
from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg

from planning.local_planners.costmap_client import Costmap2D, Costmap2DClient

import rclpy
import rclpy.wait_for_message
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from geometry_msgs.msg import TransformStamped, Twist


class MockCostmap(Costmap2DClient):
    def __init__(self):
        pass

    def setup_map_from_img(self, img_path: str):
        resolution = 0.2
        origin = jnp.array((0, 0))
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        img = img.astype(np.int32) * 100 / 255
        img[img == 0] = 1  # Makes costmap looks better.
        size_y = img.shape[0]
        size_x = img.shape[1]
        self.map = Costmap2D(
            resolution,
            size_x,
            size_y,
            origin,
            jnp.array(img).astype(jnp.int8),
        )
        self.goal = jnp.array((25.0, 25.0))
        self.init_robot_state = jnp.array((1.5, 1.5, 0.0))
        # self.init_robot_state = jnp.array((7.26, 8.86, 0.71))

    def setup_test(self):
        resolution = 1.0
        origin = jnp.array((1, 2))
        width = 8
        height = 10
        data = np.ones((height, width)) * 100
        data[0, 5] = 0
        data[3, 0] = 0
        self.map = Costmap2D(
            resolution,
            width,
            height,
            origin,
            jnp.array(data),
        )
        # self.init_robot_state = jnp.zeros(3)
        self.init_robot_state = jnp.array((3, 4, 0))
        self.goal = jnp.array((5, 5))


class MockRover(Node):
    def __init__(self):
        super().__init__("mock_rover")

        # Choose a mock map
        self.map_client = MockCostmap()
        self.declare_parameter("map", "mock_map2")
        map = self.get_parameter("map").get_parameter_value().string_value
        match map:
            case "test":
                self.map_client.setup_test()
            case path:
                self.map_client.setup_map_from_img(path)

        # Mock map publisher
        self.map_pub = self.create_publisher(OccupancyGridMsg, "/costmap", 1)
        self.map_pub_timer = self.create_timer(1 / 5, self.pub_map)

        # Mock rover state to perfectly follow control input
        self.robot_state = self.map_client.init_robot_state
        self.get_logger().info(f"Initial robot state: {self.robot_state}")
        self.dt = 0.1
        self.robot_tf_broadcaster = TransformBroadcaster(self)
        self.robot_tf_timer = self.create_timer(self.dt, self.broadcast_robot_tf)

        # Goal TF broadcaster
        self.goal = self.map_client.init_robot_state[0:2]
        self.goal_tf_broadcaster = TransformBroadcaster(self)
        self.goal_tf_timer = self.create_timer(1 / 5, self.broadcast_goal_tf)

        # Subscriber to twist command
        self.declare_parameter("cmd_twist_topic", "/autonomous/planning/mppi_twist")
        cmd_twist_topic = (
            self.get_parameter("cmd_twist_topic").get_parameter_value().string_value
        )
        self.control = jnp.zeros(2)
        self.twist_cmd_sub = self.create_subscription(
            Twist, cmd_twist_topic, self.sub_twist_cmd, 1
        )

    def broadcast_robot_tf(self):
        # Update mock rover state one timestep
        x = self.robot_state[0] + self.dt * self.control[0] * jnp.cos(
            self.robot_state[2]
        )
        y = self.robot_state[1] + self.dt * self.control[0] * jnp.sin(
            self.robot_state[2]
        )
        theta = self.robot_state[2] + self.dt * self.control[1]
        self.robot_state = jnp.array((x, y, theta))

        # Broadcast
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "map"
        t.child_frame_id = "base_link"
        t.transform.translation.x = float(self.robot_state[0])
        t.transform.translation.y = float(self.robot_state[1])
        t.transform.rotation.z = float(jnp.sin(self.robot_state[2] / 2))
        t.transform.rotation.w = float(jnp.cos(self.robot_state[2] / 2))
        self.robot_tf_broadcaster.sendTransform(t)
        self.get_logger().info(
            f"FROM MOCK ROVER: self.robot_state = {self.robot_state}"
        )
        self.get_logger().info(f"FROM MOCK ROVER: tf = {t}")

    def broadcast_goal_tf(self):
        # Broadcast static goal
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "map"
        t.child_frame_id = "local_goal"
        t.transform.translation.x = float(self.map_client.goal[0])
        t.transform.translation.y = float(self.map_client.goal[1])
        self.goal_tf_broadcaster.sendTransform(t)

    def sub_twist_cmd(self, twist_cmd: Twist):
        self.control = jnp.array((twist_cmd.linear.x, twist_cmd.angular.z))

    def pub_map(self):
        map_msg = OccupancyGridMsg()
        map_msg.header.stamp = self.get_clock().now().to_msg()
        map_msg.header.frame_id = "map"
        map_msg.info.resolution = self.map_client.map.resolution
        map_msg.info.width = self.map_client.map.size_x
        map_msg.info.height = self.map_client.map.size_y
        map_msg.info.origin.position.x = float(self.map_client.map.origin[0])
        map_msg.info.origin.position.y = float(self.map_client.map.origin[1])
        map_msg.data = self.map_client.map.data.flatten().tolist()  # column-order
        self.map_pub.publish(map_msg)


def main(args=None):
    rclpy.init(args=args)
    mock_rover = MockRover()
    rclpy.spin(mock_rover)
    mock_rover.destroy_node()
    rclpy.shutdown()
