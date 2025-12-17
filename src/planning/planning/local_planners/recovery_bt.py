import math
import time
from enum import Enum
from typing import Callable

import jax.numpy as jnp

from geometry_msgs.msg import Twist

# Recovery behavior tree, which has a selector/fallback composite node as tree root,
# and tries one by one in order the recovery behavior nodes (leaves) until one succeeds.
# This is just some temporary terrible code for URC.

TIMEOUT = 20  # [s]


class RecoveryBehavior(Enum):
    DriveBackward = 0
    DriveForward = 1
    Finished = 2


class RecoveryBT:
    class State(Enum):
        RUNNING = 0
        SUCCESS = 1
        FAILURE = 2

    def __init__(self, planner, stuck: Callable[[], bool]):
        self.planner = planner
        self.logger = planner.get_logger()
        self.old_sequence_index = -1
        self.sequence_index = 0
        self.behavior_start_time = time.perf_counter()
        self.stuck = stuck
        self.recovery_twist = Twist()
        self.tree_state = RecoveryBT.State.RUNNING

    def get_current_state(self) -> State:
        return self.tree_state

    def get_twist(self) -> Twist:
        return self.recovery_twist

    def reset(self):
        self.old_sequence_index = -1
        self.sequence_index = 0
        self.recovery_twist = Twist()
        self.tree_state = RecoveryBT.State.RUNNING

    def advance_sequence(self):
        self.old_sequence_index = self.sequence_index
        self.sequence_index += 1

    def _just_entered(self):
        """Return true if BT just entered this behavior"""
        return self.sequence_index != self.old_sequence_index

    def tick(self) -> State:
        # Initialize with empty twist (do nothing).
        self.recovery_twist = Twist()
        if self.sequence_index == RecoveryBehavior.DriveBackward.value:
            # Reset timer on enter.
            if self._just_entered():
                self.behavior_start_time = time.perf_counter()

            # Check success.
            if not self.stuck():
                self.logger.info("Recovery Success: Robot is no longer stuck")
                self.tree_state = RecoveryBT.State.SUCCESS
                return self.tree_state

            # Check failure, either timeout or colliding path.
            # If so, advance to next recovery step
            elapsed_time = time.perf_counter() - self.behavior_start_time
            if elapsed_time > TIMEOUT:
                self.logger.info(
                    f"Time during {RecoveryBehavior(self.sequence_index).name} exceeds {TIMEOUT}s, "
                    "moving to next recovery step"
                )
                self.advance_sequence()
                self.tree_state = RecoveryBT.State.RUNNING
                return self.tree_state

            # Query planner for control feasibility
            v_max = self.planner.v_max
            num_control_steps = math.ceil(v_max / self.planner.no_progress_dist)
            recovery_control = jnp.array((-v_max, 0))
            recovery_control_seq = jnp.tile(recovery_control, (num_control_steps, 1))
            assert recovery_control_seq.shape == (num_control_steps, 2)
            if not self.planner.control_leads_to_traversable_path(recovery_control_seq):
                self.logger.info(
                    f"Path for {RecoveryBehavior(self.sequence_index).name} leads to collision, "
                    "moving to next recovery step"
                )
                self.advance_sequence()
                self.tree_state = RecoveryBT.State.RUNNING
                return self.tree_state

            # Recovery behavior
            self.logger.info(f"Driving backward with {v_max} m/s", throttle_duration_sec=0.5)
            self.recovery_twist.linear.x = -v_max
            self.tree_state = RecoveryBT.State.RUNNING
            self.old_sequence_index = self.sequence_index
            return self.tree_state

        elif self.sequence_index == RecoveryBehavior.DriveForward.value:
            # Reset timer on enter.
            if self._just_entered():
                self.behavior_start_time = time.perf_counter()

            # Check success.
            if not self.stuck():
                self.logger.info("Recovery Success: Robot is no longer stuck")
                self.tree_state = RecoveryBT.State.SUCCESS
                return self.tree_state

            # Check failure, either timeout or colliding path.
            # If so, advance to next recovery step
            elapsed_time = time.perf_counter() - self.behavior_start_time
            if elapsed_time > TIMEOUT:
                self.logger.info(
                    f"Time during {RecoveryBehavior(self.sequence_index).name} exceeds {TIMEOUT}s, "
                    "moving to next recovery step"
                )
                self.advance_sequence()
                self.tree_state = RecoveryBT.State.RUNNING
                return self.tree_state

            # Query planner for control feasibility
            v_max = self.planner.v_max
            num_control_steps = math.ceil(v_max / self.planner.no_progress_dist)
            recovery_control = jnp.array((v_max, 0))
            recovery_control_seq = jnp.tile(recovery_control, (num_control_steps, 1))
            assert recovery_control_seq.shape == (num_control_steps, 2)
            if not self.planner.control_leads_to_traversable_path(recovery_control_seq):
                self.logger.info(
                    f"Path for {RecoveryBehavior(self.sequence_index).name} leads to collision, "
                    "moving to next recovery step"
                )
                self.advance_sequence()
                self.tree_state = RecoveryBT.State.RUNNING
                return self.tree_state

            # Recovery behavior
            self.logger.info(f"Driving forward with {v_max} m/s", throttle_duration_sec=0.5)
            self.recovery_twist.linear.x = v_max
            self.tree_state = RecoveryBT.State.RUNNING
            self.old_sequence_index = self.sequence_index
            return self.tree_state

        else:
            # FAILURE
            self.logger.info("Recovery failed.")
            self.tree_state = RecoveryBT.State.FAILURE
            self.old_sequence_index = self.sequence_index
            return self.tree_state
