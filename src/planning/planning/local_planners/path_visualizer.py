from typing import Tuple

import jax
from numpy.typing import NDArray
from visualization_msgs.msg import Marker, MarkerArray

from rclpy.node import Node

from geometry_msgs.msg import Point
from std_msgs.msg import Header


class PathVisualizer:
    def __init__(self, node: Node, map_frame: str):
        self.node = node
        self.map_frame = map_frame
        self.publisher = self.node.create_publisher(MarkerArray, "/local_planner/rollouts", 1)

    def publish(self, paths: jax.Array | NDArray, color: Tuple, namespace: str) -> None:
        """
        Publishes the given paths as rviz markers
        :param paths: array of shape(N, T, 3) representing paths, each containing a list of states
                      (x,y,heading)
        :param color: tuple (r, g, b, a)
        """
        marker_header = Header()
        marker_header.stamp = self.node.get_clock().now().to_msg()
        marker_header.frame_id = self.map_frame
        marker_array = MarkerArray()
        for i, rollout in enumerate(paths):
            marker = Marker()
            marker.header = marker_header
            marker.ns = namespace
            marker.id = i
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.05  # line width
            marker.color.r = color[0]
            marker.color.g = color[1]
            marker.color.b = color[2]
            marker.color.a = color[3]
            marker.points = [Point(x=float(pt[0]), y=float(pt[1]), z=0.0) for pt in rollout]
            marker_array.markers.append(marker)
        self.publisher.publish(marker_array)
