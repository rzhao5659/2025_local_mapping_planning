import time
from enum import Enum
from functools import partial

import jax
import jax.numpy as jnp

from planning.local_planners.costmap_client import (
    LETHAL,
    UNKNOWN,
    Costmap2D,
    Costmap2DClient,
)
from planning.local_planners.path_visualizer import PathVisualizer
from planning.local_planners.recovery_bt import RecoveryBT

import rclpy
import rclpy.logging
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from geometry_msgs.msg import Twist
from std_msgs.msg import String

UNKNOWN_TRAV_COST = 50
COLLISION_COST = 1000
NUM_OCCUPIED_CELLS_FOR_COLLISION = 5

DISPLAY_BEST_ROLLOUT_COLOR = (1.0, 0.5, 0.0, 1.0)  # (r, g, b, a)
DISPLAY_ROLLOUTS_COLOR = (0.5, 0.25, 0.0, 1.0)
DISPLAY_RECOVERY_COLOR = (0.5, 0.0, 0.5, 1.0)


class PlannerState(Enum):
    RECOVERY_STUCK = 1
    RECOVERY_NO_PATH = 2
    DRIVE = 3
    STOP = 4


class MPPI(Node):
    """
    MPPI local planner.
    """

    def load_parameters(self) -> None:
        # TF
        self.declare_parameter("base_link_frame", "base_link")
        self.declare_parameter("map_frame", "map")

        # Input map
        self.declare_parameter("costmap_topic", "/costmap")
        # rviz
        self.declare_parameter("visualize_rollouts", False)
        self.declare_parameter("visualize_best_rollout", True)
        # debug
        self.declare_parameter("debug_mode", False)
        # mppi
        self.declare_parameter("within_goal_distance", 1.0)
        self.declare_parameter("dist_weight", 2.0)
        self.declare_parameter("T", 40)
        self.declare_parameter("N", [200, 100])
        self.declare_parameter("v_variance", 0.10)
        self.declare_parameter("w_variance", 0.3)
        self.declare_parameter("n_iterations", 2)
        self.declare_parameter("dt", 0.2)
        self.declare_parameter("reset_nom_control_distance", 5.0)
        self.declare_parameter("temperature", 0.5)
        self.declare_parameter("gamma", 0.001)
        self.declare_parameter("track_width", 1.1)
        self.declare_parameter("v_max", 1.6)
        self.declare_parameter("no_progress_time_limit", 10)
        self.declare_parameter("no_progress_dist", 0.5)
        self.declare_parameter("recovery_w", 0.5)

        # Load parameters as attributes
        self.map_frame = self.get_parameter("map_frame").value
        self.base_link_frame = self.get_parameter("base_link_frame").value

        self.costmap_topic = self.get_parameter("costmap_topic").value
        self.visualize_best_rollout = self.get_parameter("visualize_best_rollout").value
        self.visualize_rollouts = self.get_parameter("visualize_rollouts").value
        self.debug_mode = self.get_parameter("debug_mode").value

        self.within_goal_distance = self.get_parameter("within_goal_distance").value
        self.dist_weight = self.get_parameter("dist_weight").value
        self.T = self.get_parameter("T").value
        self.N = jnp.array(self.get_parameter("N").value, dtype=jnp.uint32)
        self.v_variance = self.get_parameter("v_variance").value
        self.w_variance = self.get_parameter("w_variance").value
        self.n_iterations = self.get_parameter("n_iterations").value
        self.dt = self.get_parameter("dt").value
        self.reset_nom_control_distance = self.get_parameter(
            "reset_nom_control_distance"
        ).value
        self.temperature = self.get_parameter("temperature").value
        self.gamma = self.get_parameter("gamma").value
        self.track_width = self.get_parameter("track_width").value
        self.v_max = self.get_parameter("v_max").value

        self.no_progress_time_limit = self.get_parameter("no_progress_time_limit").value
        self.no_progress_dist = self.get_parameter("no_progress_dist").value
        self.recovery_w = self.get_parameter("recovery_w").value

        # Derived parameters
        self.w_max = self.v_max / (self.track_width / 2)

        # Print out parameters
        self.get_logger().info("MPPI parameters:")
        self.get_logger().info(f"map_frame: {self.map_frame}")
        self.get_logger().info(f"base_link_frame: {self.base_link_frame}")
        self.get_logger().info(f"costmap_topic: {self.costmap_topic}")
        self.get_logger().info(f"visualize_best_rollout: {self.visualize_best_rollout}")
        self.get_logger().info(f"visualize_rollouts: {self.visualize_rollouts}")
        self.get_logger().info(f"within_goal_distance: {self.within_goal_distance}")
        self.get_logger().info(f"dist_weight: {self.dist_weight}")
        self.get_logger().info(f"T: {self.T}")
        self.get_logger().info(f"N: {self.N}")
        self.get_logger().info(f"v_variance: {self.v_variance}")
        self.get_logger().info(f"w_variance: {self.w_variance}")
        self.get_logger().info(f"n_iterations: {self.n_iterations}")
        self.get_logger().info(f"dt: {self.dt}")
        self.get_logger().info(
            f"reset_nom_control_distance: {self.reset_nom_control_distance}"
        )
        self.get_logger().info(f"temperature: {self.temperature}")
        self.get_logger().info(f"gamma: {self.gamma}")
        self.get_logger().info(f"track_width: {self.track_width}")
        self.get_logger().info(f"v_max (when w = 0): {self.v_max}")
        self.get_logger().info(f"Derived w_max (when v = 0): {self.w_max}")

    def __init__(self, map_client=None) -> None:
        super().__init__("mppi_planner")

        self.rng_key = jax.random.key(0)
        self.load_parameters()
        self.control_primitives = self.set_control_primitives()
        self.control_cov = jnp.diag(jnp.array((self.v_variance, self.w_variance)))
        self.robot_state: jax.Array | None = None  # (x, y, theta)
        self.goal: jax.Array | None = None  # (x, y)

        # Starts a map client that handles all map-related functions.
        if map_client is None:
            map_client = Costmap2DClient(self, self.costmap_topic)
        self.map_client = map_client

        # rviz
        self.path_visualizer = PathVisualizer(self, self.map_frame)
        self.gen_rollouts: jax.Array | None = None
        self.best_gen_rollout = None

        # debug
        if self.debug_mode:
            self.N = jnp.array([5, 0])
            self.get_logger().set_level(rclpy.logging.LoggingSeverity.DEBUG)
            self.visualize_rollouts = False
            self.visualize_best_rollout = False
        else:
            self._get_rollout_cost = jax.jit(self._get_rollout_cost)  # type:ignore

        # precompile all JIT functions at the start
        self.get_logger().info("Precompiling...")
        self._precompile_jit()
        self.get_logger().info("Precompilation finished")

        # state-machine related variables
        # TODO: use a state machine library
        self.state = PlannerState.STOP
        self.old_state = PlannerState.STOP
        self.old_robot_state: jax.Array | None = None
        self.recovery_prev_angle: jax.Array | None = None
        self.no_progress_timer_started = False
        self.stuck_recovery_bt = RecoveryBT(self, self.recovery_not_yet_succesful)
        self.get_logger().info("MPPI initialized")

        # Subscriber for the current local goal
        self.reentrant_cb_group = ReentrantCallbackGroup()
        self.create_subscription(
            String,
            "/autonomous/planning/local_goal",
            self.set_local_goal,
            1,
            callback_group=self.reentrant_cb_group,
        )

        # Subscriber for the transform tree
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Timers for planning and publishing the autonomous twist
        self.create_timer(0.2, self.publish_twist)

        # Publisher for the autonomous twist, passed to the drive stack
        self.twist_publisher = self.create_publisher(
            Twist, "/autonomous/planning/mppi_twist", 1
        )
        self.twist = Twist()

    def _precompile_jit(self) -> None:
        """Call all JIT functions with dummy inputs to compile them"""
        # Make a dummy goal and run mppi step one time.
        self.goal = jnp.ones(2) * 99.0
        self.robot_state = jnp.zeros(3)
        self._mppi_step()
        self.goal = None
        self.robot_state = None

    def _just_entered_state(self):
        return self.old_state != self.state

    def recovery_not_yet_succesful(self):
        return self.check_stuck_status()

    def set_control_primitives(self):
        # Shape (T, 2)
        mid_v = jnp.ones(self.T) * self.v_max / 2
        zeros = jnp.zeros(self.T)
        mid_straight = jnp.vstack((mid_v, zeros)).T
        return [
            self.initialize_nominal_control(),
            mid_straight,
        ]

    def initialize_nominal_control(self) -> jax.Array:
        """
        Returns the initial nominal control,
        initialized as control to drive straight with half speed
        """
        v_half = self.v_max / 2
        half_speed_straight_control = jnp.tile(
            jnp.array((v_half, 0)), (self.T, 1)
        ).astype(jnp.float32)
        return half_speed_straight_control

    @staticmethod
    @jax.jit
    def _at_goal_jit(
        pos: jax.Array, goal: jax.Array, within_goal_distance: float
    ) -> jax.Array:
        return jnp.linalg.norm((pos - goal), axis=1) <= within_goal_distance

    def at_goal(self, pos: jax.Array) -> jax.Array:
        return MPPI._at_goal_jit(pos, self.goal, self.within_goal_distance)

    @partial(jax.jit, static_argnums=[0])
    def _clip_control(self, control: jax.Array) -> jax.Array:
        """
        Returns a control sequence (T, 2) with feasible control values. Each row is (v,w).
        Feasible limits are based on maximum wheel linear velocity (check README.md)
        """
        # Limit linear velocity to be only positive
        control = control.at[:, 0].set(jnp.clip(control[:, 0], min=0.0))

        # Compute proportional factor k that clips control to feasible values
        k = (jnp.abs(control[:, 0]) + self.track_width / 2 * jnp.abs(control[:, 1])) / (
            self.v_max
        )

        # Broadcast from (T,) to (T,2)
        k = jnp.tile(k.reshape((-1, 1)), (1, 2))

        # Limit only infeasible values (k > 1)
        clipped_control = jnp.where(k > 1.0, control / k, control)
        return clipped_control

    @partial(jax.jit, static_argnums=[0])
    def _T_step_dyn(self, initial_state: jax.Array, control: jax.Array) -> jax.Array:
        """Perform T step dynamic simulation to get rollout."""
        rollout = jnp.zeros((self.T + 1, 3))
        rollout = rollout.at[0].set(initial_state)
        for i in range(self.T):
            rollout = rollout.at[i + 1, :].set(
                self._one_step_dyn(rollout[i, :], control[i, :])
            )
        return rollout

    @partial(jax.jit, static_argnums=[0])
    def _one_step_dyn(self, state: jax.Array, control: jax.Array) -> jax.Array:
        """Unicycle model"""
        x = state[0] + self.dt * control[0] * jnp.cos(state[2])
        y = state[1] + self.dt * control[0] * jnp.sin(state[2])
        theta = state[2] + self.dt * control[1]
        return jnp.array((x, y, theta))

    def control_leads_to_traversable_path(self, control: jax.Array):
        # Convert control shape to (T, 2)
        if len(control) > self.T:
            control = control[: self.T]
        elif len(control) < self.T:
            zeros = jnp.zeros((self.T - len(control), 2))
            control = jnp.vstack((control, zeros))
        assert control.shape == (self.T, 2)

        # Get simulated path
        initial_state = self.robot_state
        rollout = self._T_step_dyn(initial_state, control)
        self.path_visualizer.publish(
            rollout[jnp.newaxis, :], color=DISPLAY_RECOVERY_COLOR, namespace="recovery"
        )

        # Check collision for each state in simulated path
        rollout_map_pos = self.map_client.world_to_map(
            rollout[:, 0:2],
        )
        collision_costs = COLLISION_COST * jnp.logical_not(
            self.map_client.is_traversable(rollout_map_pos)
        )
        if jnp.sum(collision_costs) > NUM_OCCUPIED_CELLS_FOR_COLLISION * COLLISION_COST:
            return False
        return True

    def _get_rollout_cost(
        self,
        rollout: jax.Array,
        goal: jax.Array,
        map: Costmap2D,
    ) -> jax.Array:
        """
        Return the state-dependent cost of the simulated state trajectory `rollout`. See README.md
        :param rollout: jnp.array of shape (T,3) that represents T-steps 2D state (x,y,theta) traj.

        Note that all costs (except collision) are normalized to [0,1] before summation.
        """
        # Mark all states beyond that state that reached goal as at goal as well,
        # so these states don't incur costs.
        at_goal = self._at_goal_jit(rollout[:, 0:2], goal, self.within_goal_distance)
        first_at_goal = jnp.argmax(at_goal)
        val = at_goal[first_at_goal]
        mask = jnp.arange(at_goal.shape[0]) >= first_at_goal
        mask = jnp.logical_and(mask, val)
        at_goal = (at_goal * ~mask) | mask

        # Collision cost
        rollout_map_pos = self.map_client._world_to_map_jit(
            rollout[:, 0:2], map.origin, map.resolution
        )
        collision_costs = COLLISION_COST * jnp.logical_not(
            self.map_client._is_traversable_jit(
                map,
                rollout_map_pos,
            )
        )
        # Incur cost only for those states not at goal.
        collision_costs = jnp.where(at_goal, 0, collision_costs)
        cum_collision_cost = jnp.sum(collision_costs)

        # Traversability cost
        trav_costs = map.data[rollout_map_pos[:, 0], rollout_map_pos[:, 1]]
        # Consider unknown as traversable with half risk
        out_of_bounds = self.map_client._is_out_of_bounds_jit(
            rollout_map_pos[:, 0:2], map.size_x, map.size_y
        )
        trav_costs = jnp.where(out_of_bounds, UNKNOWN, trav_costs)
        trav_costs = jnp.where(trav_costs == UNKNOWN, UNKNOWN_TRAV_COST, trav_costs)
        trav_costs = jnp.where(at_goal, 0, trav_costs)
        cum_trav_cost = jnp.sum(trav_costs / LETHAL)

        # Distance to goal cost
        initial_robot_pos = rollout[0, 0:2]
        dist_to_goal = jnp.linalg.norm((rollout[:, 0:2] - goal), axis=1)
        max_dist_to_goal = jnp.linalg.norm(initial_robot_pos - goal)
        dist_to_goal_costs = dist_to_goal / max_dist_to_goal
        dist_to_goal_costs = jnp.where(at_goal, 0, dist_to_goal_costs)
        cum_dist_to_goal_cost = jnp.sum(dist_to_goal_costs)
        final_cost = (
            cum_collision_cost
            + cum_trav_cost
            + self.dist_weight * cum_dist_to_goal_cost
        )

        # DEBUG PRINT
        self.get_logger().debug(f"{rollout=}")
        self.get_logger().debug(f"{rollout_map_pos=}")
        self.get_logger().debug(f"{at_goal=}")
        self.get_logger().debug(f"{collision_costs=}")
        self.get_logger().debug(f"{trav_costs=}")
        self.get_logger().debug(f"{cum_trav_cost=}")
        self.get_logger().debug(f"{final_cost=}")
        if self.debug_mode:
            breakpoint()

        return final_cost

    @staticmethod
    @jax.jit
    def _get_weights_for_samples(
        temperature: float,
        sample_costs: jax.Array,
    ) -> jax.Array:
        """
        Compute weight for each sampled control perturbation, which are used for updating
        the nominal control.
        :param temperature: controls weight computation.
        Low being very selective, and high give equal weights over larger range of sample_costs.
        :param sample_costs: shape(N,1) array that represent cost for each sampled
        control perturbation.
        :return sample_weights: shape(N,1) array that represent weight for each sampled control
        perturbation during nominal control update.
        """
        min_cost = jnp.min(sample_costs)
        # Shift minimum cost to 0.0 for numerical stability (all samples large cost -> 0/0 issue)
        weights = jnp.exp(-(sample_costs - min_cost) / temperature)
        sum_weights = jnp.sum(weights)
        sample_weights = weights / sum_weights
        return sample_weights

    @staticmethod
    @jax.jit
    def _update_nominal_control_with_weighted_sum(
        nominal_control: jax.Array,
        control_perturbations: jax.Array,
        weights: jax.Array,
    ) -> jax.Array:
        """
        Update nominal control adding a weighted sum of all perturbations,
        where weights depends on their evaluated costs.

        :param control_perturbations: shape(N, T, 2)
        :param nominal_control: shape(T, 2)
        :param weights: shape(N, )
        :return updated_nominal_control: shape(T, 2)
        """
        added_control = jnp.zeros_like(nominal_control)
        for i in range(len(control_perturbations)):
            control_perturbation = control_perturbations[i]
            weight = weights[i]
            added_control = added_control + control_perturbation * weight
        return nominal_control + added_control

    @staticmethod
    @jax.jit
    def _update_nominal_control_with_min(
        nominal_control: jax.Array,
        control_perturbations: jax.Array,
        weights: jax.Array,
    ) -> jax.Array:
        """
        Update nominal control using max weight (min cost) perturbation.
        :param control_perturbations: shape(N, T, 2)
        :param nominal_control: shape(T, 2)
        :param weights: shape(N, )
        :return updated_nominal_control: shape(T, 2)
        """
        return nominal_control + control_perturbations[jnp.argmax(weights)]

    @staticmethod
    def update_nominal_control(
        nominal_control: jax.Array,
        control_perturbations: jax.Array,
        weights: jax.Array,
        use_min: bool = False,
    ) -> jax.Array:
        """
        Update nominal control
        :param control_perturbations: shape(N, T, 2)
        :param nominal_control: shape(T, 2)
        :param weights: shape(N, )
        :return updated_nominal_control: shape(T, 2)
        """
        if use_min:
            updated_nom_control = MPPI._update_nominal_control_with_min(
                nominal_control, control_perturbations, weights
            )
        else:
            updated_nom_control = MPPI._update_nominal_control_with_weighted_sum(
                nominal_control, control_perturbations, weights
            )
        return updated_nom_control

    @partial(jax.jit, static_argnums=[0])
    def _get_control_cost(
        self,
        gamma: float,
        nominal_control: jax.Array,
        control_perturbation: jax.Array,
    ) -> jax.Array:
        """
        Returns a specific, control-dependent term that appears from MPPI theory.
        It's required to maintain optimality from information theory perspective and
        helps smoothing out control between iterations if gamma is high enough.
        """
        control_cost = jnp.array(0.0)
        for t in range(self.T):
            control_cost += (
                nominal_control[t, 0] * control_perturbation[t, 0] / (self.v_variance)
            )
            control_cost += (
                nominal_control[t, 1] * control_perturbation[t, 1] / (self.w_variance)
            )
        return gamma * control_cost

    def _sample_control_perturbations(self, N: int) -> jax.Array:
        """Return N samples of control perturbations of shape (T,2)"""
        key, subkey = jax.random.split(self.rng_key)
        control_perturbations = jax.random.multivariate_normal(
            subkey, mean=jnp.array((0, 0)), cov=self.control_cov, shape=(N, self.T)
        )
        self.rng_key = key
        return control_perturbations

    def _mppi_step(self, update_best_rollout=True) -> bool:
        """
        Apply one iteration of MPPI to refine nominal control sequence in place,
        and returns true if the nominal control sequence doesn't result in collision.
        """
        assert self.robot_state is not None
        assert self.goal is not None

        initial_state = self.robot_state
        rollouts = []
        rollouts_costs = []
        control_perturbations = []
        min_costs = jnp.zeros(len([i for i in self.N if i != 0]))

        # Sample around control primitives
        for i in range(len(self.control_primitives)):
            u = self.control_primitives[i]
            N = self.N[i]
            if N == 0:
                continue
            control_perturbations_i = self._sample_control_perturbations(int(N))
            controls_i = jax.vmap(self._clip_control)(u + control_perturbations_i)
            control_perturbations_i = controls_i - u
            rollouts_i = jax.vmap(self._T_step_dyn, in_axes=[None, 0])(
                initial_state, controls_i
            )

            if self.debug_mode:
                self.path_visualizer.publish(
                    rollouts_i, DISPLAY_ROLLOUTS_COLOR, "rollouts"
                )

            rollouts_state_costs_i = jax.vmap(
                self._get_rollout_cost, in_axes=[0, None, None]
            )(rollouts_i, self.goal, self.map_client.map)
            rollouts_control_costs_i = jax.vmap(
                self._get_control_cost, in_axes=[None, None, 0]
            )(self.gamma, self.control_primitives[0], control_perturbations_i)
            rollouts_costs_i = rollouts_state_costs_i + rollouts_control_costs_i

            # Store
            min_costs = min_costs.at[i].set(jnp.min(rollouts_costs_i))
            rollouts.append(rollouts_i)
            rollouts_costs.append(rollouts_costs_i)
            control_perturbations.append(control_perturbations_i)

        best_control_set = jnp.argmin(min_costs)

        # Update nominal control
        weights = self._get_weights_for_samples(
            self.temperature, rollouts_costs[best_control_set]
        )
        self.control_primitives[0] = MPPI.update_nominal_control(
            self.control_primitives[best_control_set],
            control_perturbations[best_control_set],
            weights,
            use_min=False,
        )
        best_gen_rollout = self._T_step_dyn(initial_state, self.control_primitives[0])

        # Prefer using nominal control over minimum cost path if it doesn't collide.
        # If both collides return false for failure.
        min_rollout_cost = min(rollouts_costs[best_control_set])
        if min_rollout_cost > NUM_OCCUPIED_CELLS_FOR_COLLISION * COLLISION_COST:
            return False

        nom_control_rollout_cost = self._get_rollout_cost(
            best_gen_rollout, self.goal, self.map_client.map
        )
        if nom_control_rollout_cost > NUM_OCCUPIED_CELLS_FOR_COLLISION * COLLISION_COST:
            # Use minimum cost path instead
            # TODO: this is more optimal but dont have time to debug.
            # self.control_primitives[0] = (
            #     self.control_primitives[best_control_set]
            #     + control_perturbations[best_control_set][min_rollout_idx]
            # )
            self.control_primitives[0] = MPPI.update_nominal_control(
                self.control_primitives[best_control_set],
                control_perturbations[best_control_set],
                weights,
                use_min=True,
            )
            best_gen_rollout = self._T_step_dyn(
                initial_state, self.control_primitives[0]
            )

        self.gen_rollouts = jnp.concatenate(rollouts, axis=0)
        if update_best_rollout:
            self.best_gen_rollout = best_gen_rollout
        return True

    def update_robot_state(self) -> None:
        # Lookup robot position (from /map to /baselink)
        from_frame = self.map_frame
        to_frame = self.base_link_frame
        try:
            robot_tf = self.tf_buffer.lookup_transform(
                from_frame, to_frame, rclpy.time.Time()
            )
            theta = (
                jnp.atan2(robot_tf.transform.rotation.z, robot_tf.transform.rotation.w)
                * 2
            )
            self.robot_state = jnp.array(
                (
                    robot_tf.transform.translation.x,
                    robot_tf.transform.translation.y,
                    theta,
                ),
                dtype=jnp.float32,
            )

            # curr_time = self.get_clock().now().seconds_nanoseconds()[0]
            # self.get_logger().info(
            #     f"Robot state: {self.robot_state} at timestamp: {robot_tf.header.stamp.sec}"
            #     f"({(curr_time - robot_tf.header.stamp.sec):.3f} s ago)",
            #     throttle_duration_sec=1.0,
            # )

            # Initialize old_robot_state.
            if self.old_robot_state is None:
                self.old_robot_state = self.robot_state

        except TransformException as e:
            self.get_logger().error(
                f"Could not transform {from_frame} to {to_frame}: {e}",
                throttle_duration_sec=1.0,
            )
            self.robot_state = None

    def check_stuck_status(self) -> bool:
        """Return True if robot is stuck around same place for long period of time"""
        if self.robot_state is None or self.old_robot_state is None:
            return False

        if (
            jnp.linalg.norm(self.robot_state[0:2] - self.old_robot_state[0:2])
            < self.no_progress_dist
        ):
            # Start timer
            if self.no_progress_timer_started is False:
                self.no_progress_timer_started = True
                self.no_progress_start_time = (
                    self.get_clock().now().seconds_nanoseconds()[0]
                )
            else:
                elapsed_time = (
                    self.get_clock().now().seconds_nanoseconds()[0]
                    - self.no_progress_start_time
                )
                if elapsed_time > self.no_progress_time_limit:
                    return True
        else:
            # Reset when it moves distance >= no progress dist.
            self.no_progress_timer_started = False
            self.old_robot_state = self.robot_state
            self.no_progress_start_time = (
                self.get_clock().now().seconds_nanoseconds()[0]
            )
        return False

    def set_local_goal(self, local_goal: String | None) -> None:
        """
        Set the name of the transform that the local planner should set as its local goal.
        If the name is an empty string, the local goal will be unset.

        :param msg: A `String` representing the name of the transform to target.
        """
        if local_goal is None or local_goal.data == "" or local_goal.data is None:
            self.local_goal_frame = None
            self.goal = None
        else:
            self.local_goal_frame = local_goal.data

            # Lookup goal position
            from_frame = self.map_frame
            to_frame = self.local_goal_frame
            self.old_goal = self.goal
            try:
                translation = self.tf_buffer.lookup_transform(
                    from_frame, to_frame, rclpy.time.Time()
                ).transform.translation
                self.goal = jnp.array((translation.x, translation.y), dtype=jnp.float32)

                # Reset nominal control if new goal is too far from old goal.
                if self.old_goal is not None:
                    if (
                        jnp.linalg.norm(self.old_goal - self.goal)
                        > self.reset_nom_control_distance
                    ):
                        self.control_primitives[0] = self.initialize_nominal_control()
                        self.get_logger().info(
                            "Nominal control was reset due to new goal"
                        )

            except TransformException as e:
                self.get_logger().error(
                    f"Could not transform {from_frame} to {to_frame}: {e}"
                )
                self.local_goal_frame = None
                self.goal = None

            self.get_logger().info(
                f"New goal received: {self.local_goal_frame} at {self.goal}",
                throttle_duration_sec=1.0,
            )

    def plan_twist(self) -> None:
        """Act as `tick` for the local planner state machine and updates twist command."""

        start_time = time.time()

        self.twist = Twist()
        self.update_robot_state()
        self.get_logger().info(
            f"Prev state: {self.old_state}, Current state: {self.state}.",
            throttle_duration_sec=1.0,
        )

        if self.state == PlannerState.STOP:
            # This state is entered when
            # 1) Goal/Robot state is None.
            # 2) Robot has collided.
            # 3) Robot has arrived goal.
            #
            # The first condition can happen under three cases,
            # and requires user to set goal to move out of STOP state.
            # a) Goal/Robot state is not received.
            # b) Goal is set to None during RECOVERY or DRIVE state,
            #    when robot is stuck.
            # c) Goal is set to None during RECOVERY state to represent recovery failure
            #    (when robot can't find any path despite rotating 360 degrees)

            # If none of these conditions are true, exit this state to PlannerState.DRIVE
            self.best_gen_rollout = None
            self.gen_rollouts = None
            self.get_logger().info(
                "Setting zero twist as command.", throttle_duration_sec=1.0
            )
            if (
                self.goal is not None
                and self.robot_state is not None
                and not self.at_goal(self.robot_state[jnp.newaxis, 0:2])
            ):
                self.get_logger().info(
                    "Changing state from STOP to DRIVE",
                )
                self.old_state = self.state
                self.state = PlannerState.DRIVE
                return

        elif self.state == PlannerState.DRIVE:
            if self._just_entered_state():
                self.get_logger().info("RESET TIMER")
                # Reset stuck timer
                self.no_progress_timer_started = False

            if (
                self.goal is None
                or self.robot_state is None
                or self.old_robot_state is None
            ):
                self.get_logger().warning(
                    "Goal or robot state not found. Changing state from DRIVE to STOP",
                )
                self.old_state = self.state
                self.state = PlannerState.STOP
                return

            if self.at_goal(self.robot_state[jnp.newaxis, 0:2]):
                self.get_logger().info(
                    f"Goal at {self.goal} reached. Changing state from DRIVE to STOP",
                )
                self.old_state = self.state
                self.state = PlannerState.STOP
                return

            if self.check_stuck_status():
                self.get_logger().warning(
                    f"Robot is stuck around {self.old_robot_state[0:2]}"
                    f" for more than {self.no_progress_time_limit}s. "
                    "Changing state from DRIVE to RECOVERY_STUCK"
                )
                self.old_state = self.state
                self.state = PlannerState.RECOVERY_STUCK
                return

            # Run MPPI
            success = False
            for _ in range(self.n_iterations):
                success = self._mppi_step()

            # If nominal control leads to collision, reset it to brake and switch to RECOVERY state.
            if not success:
                self.get_logger().warning(
                    "All paths lead to collision. Braking and switching to RECOVERY_NO_PATH state"
                )
                self.control_primitives[0] = jnp.zeros((self.T, 2))
                self.best_gen_rollout = None
                self.gen_rollouts = None
                self.old_state = self.state
                self.state = PlannerState.RECOVERY_NO_PATH
                return

            # Set twist to first step of nominal control
            cmd_v = self.control_primitives[0][0, 0]
            cmd_w = self.control_primitives[0][0, 1]
            self.twist.linear.x = float(cmd_v)
            self.twist.angular.z = float(cmd_w)
            self.get_logger().info(
                f"First five steps of control: {jnp.round(self.control_primitives[0][0:5], 3)}",
                throttle_duration_sec=1.0,
            )

            end_time = time.time()
            self.get_logger().info(
                f"plan_twist took {end_time - start_time}s", throttle_duration_sec=1.0
            )

        else:
            # RECOVERY_NO_PATH or RECOVERY_STUCK
            self.best_gen_rollout = None
            self.gen_rollouts = None

            if (
                self.goal is None
                or self.robot_state is None
                or self.old_robot_state is None
            ):
                self.get_logger().warning(
                    f"Goal or robot state not found. Changing state from {self.state} to STOP",
                )
                self.old_state = self.state
                self.state = PlannerState.STOP
                return

            if self.state == PlannerState.RECOVERY_NO_PATH:
                # Recovery mode entered due to mppi can't find a non-colliding path.
                # This could happen either because large obstacles near nominal control,
                # blocking all paths,
                # or because state estimation error shifting robot position to occupied cells.

                # Reset nominal control to a a reasonably high velocity control and query planner.
                # This avoids planner finding small, feasible control that just spins in place.
                self.control_primitives[0] = jnp.tile(
                    jnp.array((self.v_max / 2, 0)), (self.T, 1)
                ).astype(jnp.float32)
                for _ in range(self.n_iterations):
                    success = self._mppi_step(update_best_rollout=False)
                if success:
                    self.get_logger().info(
                        f"Found non-colliding path. Switching from {self.state} to DRIVE state"
                    )
                    self.recovery_prev_angle = None
                    self.old_state = self.state
                    self.state = PlannerState.DRIVE
                    return

                # Spin in place CCW and update accumulated rotation.
                # Recovery is considered to have failed if the robot has rotated over 360 degrees.
                # When it does, we set goal to None (to force user to set goal again),
                # and switch to STOP state.
                self.twist.angular.z = self.recovery_w
                if self.recovery_prev_angle is None:
                    self.recovery_prev_angle = self.robot_state[2]
                    self.recovery_accum_rotation = 0.0
                else:
                    self.recovery_accum_rotation += self._get_angle_diff_signed(
                        self.recovery_prev_angle, self.robot_state[2]
                    )
                    self.recovery_prev_angle = self.robot_state[2]
                self.get_logger().info(
                    f"Spinning CCW with {self.recovery_w} rad/s "
                    f"accumulated rotation {self.recovery_accum_rotation * 180.0 / jnp.pi:.2f}deg.",
                    throttle_duration_sec=1.0,
                )

                if jnp.abs(self.recovery_accum_rotation) > 2 * jnp.pi:
                    self.get_logger().info(
                        "Recovery Failed: Robot has rotated 360 degrees and couldn't find a path."
                        f" Switching from {self.state} to STOP state"
                    )
                    self.recovery_prev_angle = None
                    self.set_local_goal(None)
                    self.old_state = self.state
                    self.state = PlannerState.STOP
                    return

            else:
                # self.state == PlannerState.RECOVERY_STUCK
                if (
                    self.stuck_recovery_bt.get_current_state()
                    == RecoveryBT.State.RUNNING
                ):
                    self.stuck_recovery_bt.tick()
                    recovery_twist = self.stuck_recovery_bt.get_twist()
                    self.twist = recovery_twist

                elif (
                    self.stuck_recovery_bt.get_current_state()
                    == RecoveryBT.State.SUCCESS
                ):
                    self.get_logger().info(f"Changing State from {self.state} to DRIVE")
                    self.stuck_recovery_bt.reset()
                    self.old_state = self.state
                    self.state = PlannerState.DRIVE
                    return

                else:
                    # RecoveryBT.State.FAILURE
                    self.get_logger().info(
                        f"Setting goal to None and Changing State from {self.state} to STOP"
                    )
                    self.set_local_goal(None)
                    self.old_state = self.state
                    self.state = PlannerState.STOP
                    self.stuck_recovery_bt.reset()
                    return

        self.old_state = self.state

    def _get_angle_diff_signed(self, ang1, ang2):
        "Return the signed angle difference from ang1 to ang2 (positive being CCW)"
        return (ang2 - ang1 + jnp.pi) % (2 * jnp.pi) - jnp.pi

    def publish_twist(self):
        self.plan_twist()
        self.twist_publisher.publish(self.twist)

        if self.visualize_best_rollout and self.best_gen_rollout is not None:
            self.path_visualizer.publish(
                self.best_gen_rollout[jnp.newaxis, :],
                DISPLAY_BEST_ROLLOUT_COLOR,
                "best_rollout",
            )
        if self.visualize_rollouts and self.gen_rollouts is not None:
            self.path_visualizer.publish(
                self.gen_rollouts, DISPLAY_ROLLOUTS_COLOR, "rollouts"
            )

        # Shift nominal control for next iteration.
        tmp_last_control = self.control_primitives[0][-1, :].copy()
        self.control_primitives[0] = jnp.roll(
            self.control_primitives[0], shift=-1, axis=0
        )
        self.control_primitives[0] = (
            self.control_primitives[0].at[-1, :].set(tmp_last_control)
        )


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    mppi_local_planner = MPPI()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(mppi_local_planner)
    executor.spin()
    mppi_local_planner.destroy_node()
    rclpy.shutdown()


def test_main(args: list[str] | None = None) -> None:
    """
    This instantly sets local goal frame to be `local_goal`,
    so it can be tested by publishing a transform to this frame
    """
    rclpy.init(args=args)
    mppi_local_planner = MPPI()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(mppi_local_planner)

    # Set goal frame.
    goal_frame = String()
    goal_frame.data = "local_goal"
    # goal_frame.data = "A0"
    try:
        while mppi_local_planner.goal is None:
            mppi_local_planner.set_local_goal(goal_frame)
            executor.spin_once()
    except Exception as e:
        mppi_local_planner.get_logger().error(e)
        mppi_local_planner.destroy_node()
        rclpy.shutdown()

    executor.spin()
