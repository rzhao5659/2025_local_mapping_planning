from functools import partial

import jax
import jax.numpy as jnp
from nav_msgs.msg import OccupancyGrid as CostMapMsg

import rclpy
import rclpy.wait_for_message
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

UNKNOWN = -1  # This identifies unknown cells.
LETHAL = 100
jax.config.update("jax_default_device", jax.devices("cpu")[0])


@jax.tree_util.register_pytree_node_class
class Costmap2D:
    def __init__(
        self, resolution: float, size_x: int, size_y: int, origin: jax.Array, data: jax.Array
    ):
        self.resolution = resolution
        self.size_x = size_x
        self.size_y = size_y
        self.origin = origin  # real-world position for data[0,0]
        self.data = data

    @classmethod
    def from_msg(cls, map_msg: CostMapMsg) -> "Costmap2D":
        # nav_msg/OccupancyGrid msg uses an image-like convention for coordinate system:
        # occupancy_map[y, x] is +Y up, +X right, with origin at bottom-left corner.
        # For robotics/geometry usage convenience, we will tranpose it to +X right +Y up with
        # same origin.
        resolution = map_msg.info.resolution
        size_x = map_msg.info.width
        size_y = map_msg.info.height
        origin = jnp.array(
            (map_msg.info.origin.position.x, map_msg.info.origin.position.y),
            dtype=jnp.float32,
        )
        data = jnp.array(map_msg.data, dtype=jnp.int8).reshape(size_y, size_x).T
        return cls(resolution, size_x, size_y, origin, data)

    # Registering as a JAX pytree
    def tree_flatten(self):
        """Specifies which attributes are dynamic (JAX arrays) and which are static."""
        children = (
            self.origin,
            self.data,
        )  # JAX-traceable arrays
        aux_data = (
            self.resolution,
            self.size_x,
            self.size_y,
        )  # Static fields
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> "Costmap2D":
        """Reconstructs the object from its flattened components."""
        origin, data = children
        resolution, size_x, size_y = aux_data
        return cls(resolution, size_x, size_y, origin, data)


class Costmap2DClient:
    """Client to work with our nav_msgs.msg.OccupancyGridmap"""

    def __init__(self, node: Node, map_topic: str):
        self.node = node
        # Subscriber for local map
        self.map_topic = map_topic
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.node.create_subscription(CostMapMsg, self.map_topic, self.store_map, qos_profile)

        # Block until map received.
        self.node.get_logger().info(f"Waiting for costmap from {self.map_topic}")
        _, map_msg = rclpy.wait_for_message.wait_for_message(CostMapMsg, self.node, self.map_topic)
        self.store_map(map_msg)
        self.node.get_logger().info("Costmap client initialized")

    def store_map(self, map_msg: CostMapMsg) -> None:
        self.map = Costmap2D.from_msg(map_msg)

    def world_to_map(self, world_pos: jax.Array):
        return self._world_to_map_jit(world_pos, self.map.origin, self.map.resolution)

    @partial(jax.jit, static_argnums=[0])
    def _world_to_map_jit(self, world_pos, origin, resolution):
        map_pos = jnp.round((world_pos - origin) / resolution).astype(jnp.int32)
        return map_pos

    def map_to_world(self, map_pos: jax.Array):
        return self._map_to_world_jit(map_pos, self.map.origin, self.map.resolution)

    @partial(jax.jit, static_argnums=[0])
    def _map_to_world_jit(self, map_pos, origin, resolution):
        world_pos = origin + map_pos * resolution
        return world_pos

    def is_traversable(self, map_pos: jax.Array) -> jax.Array:
        return self._is_traversable_jit(self.map, map_pos)

    @partial(jax.jit, static_argnums=[0])
    def _is_traversable_jit(self, map: Costmap2D, map_pos: jax.Array) -> jax.Array:
        traversable = jnp.zeros(map_pos.shape[0], dtype=jnp.bool)
        for i in range(map_pos.shape[0]):
            traversable = traversable.at[i].set(map.data[map_pos[i, 0], map_pos[i, 1]] != LETHAL)
        # Consider unknown as traversable (otherwise it will incur collision cost)
        out_of_bounds = self._is_out_of_bounds_jit(map_pos[:, 0:2], map.size_x, map.size_y)
        traversable = jnp.where(out_of_bounds, True, traversable)
        return traversable

    def is_out_of_bounds(self, map_pos: jax.Array) -> jax.Array:
        return self._is_out_of_bounds_jit(self, map_pos, self.map.size_x, self.map.size_y)

    @partial(jax.jit, static_argnums=[0])
    def _is_out_of_bounds_jit(self, map_pos: jax.Array, size_x: int, size_y: int) -> jax.Array:
        out_of_bounds_in_x = jnp.logical_or(map_pos[:, 0] < 0, map_pos[:, 0] >= size_x)
        out_of_bounds_in_y = jnp.logical_or(map_pos[:, 1] < 0, map_pos[:, 1] >= size_y)
        out_of_bounds = jnp.logical_or(out_of_bounds_in_x, out_of_bounds_in_y)
        return out_of_bounds
