## Local Planner

This local planner is a state machine between three states (Drive, Recovery, Stop).

All state transitions happens during callback of `plan_twist`, which provides more details about it.

It starts at `Stop` until it can find robot state from tf and a goal frame is set.  The robot can also switch to this state if it has arrived its goal or if it detects it has been stucked around the same place for a while.

It mostly operates in `Drive` mode, which is the MPPI planner itself.  If it somehow can't find a non-colliding path, it switches to `Recovery` mode, which rotates the robot in place CCW while continuing to sample paths with MPPI planner.  It switches back to `Drive` mode when it finds a non-colliding path.

### Drive State: MPPI Planner
The MPPI planner is a local planner based on sampling and cost optimization (logic in `_mppi_step()` method)

It samples zero-mean gaussian velocities $(\delta v, \delta w) \sim \mathcal{N}(0, \Sigma)$ around an initial control sequence that the user provides (nominal control).  Simulating these sampled control sequences provides multiple paths.

These paths are scored based on some cost functions, and the nominal control is updated based on a weighted sum of all sampled control sequences, with the weight being computed from the score.

At each iteration, the MPPI planner updates its nominal control based on this idea, and publishes the first control (v,w) as the command twist.

The cost functions we're using are:
- Distance to goal.
- Traversability cost based on costmap.
- Collision cost: If cost in costmap exceeds some value, it's considered collision and we add an extremely large cost to it.
- Control smoothness cost (based on theory).

### Recovery State

The robot can enter recovery mode due to two reasons:
1. Stuck even if no obstacle in front of it, due to mobility challenge. (e.g., due to loose small rocks that prevents it moving)
2. No non-colliding path found. This can happen due to MPPI only sample around a control sequence.


They have different sequence of actions for recovery:

- Stuck: Sequence Run until success (driven back 1m) or timeout (10s).

    1. Drive backward at half max speed, if such path is traversable.
    2. Spin in place CCW and then CW for same duration 1s, then drive backward again.
    3. Try drive forward again.

    If none works, goes to STOP.
    Rely on state machine no progress status check to goes to next goal autonomously.


- Plan path issue:
    Rotate in place until mppi can plan a non-colliding path.


## Implementation Notes

The state machine and recovery behaviors were integrated into the planner under time constraints to address challenges encountered during the University Rover Challenge. As a result, this component has become more coupled and complex than originally intended.

Additionally, performance limitations in Python required the use of vectorization and JAX-based precompilation, which further reduced code readability.

Future work includes refactoring the state machine and recovery behaviors into separate components and potentially reimplementing MPPI controller in C++. 


## Usage
```
ros2 launch planning mppi_planner_launch.xml
```

For testing with rosbags:

`test_mppi_planner` simply executes another main function that automatically sets `/local_goal` as goal frame, so you can test by publishing a goal as a transform in `/tf` from `map_frame` to `local_goal`:

```
ros2 run tf2_ros static_transform_publisher 30 10 0 0 0 0 1 odom local_goal
ros2 bag play ramp_start
ros2 launch local_mapping local_mapping.launch.py
ros2 run planning test_mppi_planner --ros-args --param map_frame:=odom --param base_link_frame:=zed_camera_link
```

For virtual testing:

- Autonomous Simulation mode:
    1. Launch rviz2 and load `planning/rviz/mock_rover.rviz`
    2. Run `test_mppi_planner`
        ```
        ros2 launch planning test_mppi_planner_launch.xml
        ```
    3. Run mock rover with `<param name="cmd_twist_topic" value="/autonomous/planning/mppi_twist"/>`.
        ```
        ros2 launch planning mock_rover_launch.xml
        ```

        The mock rover node creates a mock costmap based on an image and '
        creates a mock rover that perfectly follows the control inputs from `cmd_twist_topic`.

- Teleoperated Simulation mode:

    1. Launch rviz2 and load `planning/rviz/mock_rover.rviz`
    2. Run `test_mppi_planner`
        ```
        ros2 launch planning test_mppi_planner_launch.xml
        ```
    3. Run mock rover with `<param name="cmd_twist_topic" value="/cmd_vel"/>`.
        ```
        ros2 launch planning mock_rover_launch.xml
        ```
    4. Run `ros2 run teleop_twist_keyboard teleop_twist_keyboard` to manually drive and verify best rollout path makes sense.

## Glossary

- Rollouts is just simulated state trajectories of shape `(T+1, 3)`, computed from sampled controls.  The +1 is due to the initial state, and it's 2D state (x, y, theta) relative to map frame.
- Control primitives is different kind of control sequences of shape `(T, 2)` from which we sample random controls from.  In the code, the first element of `self.control_primitives` is always the nominal control.
- Nominal control can be thought of as the optimal control found so far by MPPI. This can be initialized as some trivial control sequence like moving straight, and will get refined by MPPI every iteration.


## Parameters

Describing only non-obvious ones:
- `dist_weight`: Weight that balance trade-off between traversability and moving closer to goal.
- `T`: Time Horizon.   $T \times dt$ represents simulated trajectory time.
- `dt`: Time step in discrete dynamic model. Should match with planning frequency.
- `n_iterations`: Number of `self._mppi_step()`, i.e., number of nominal control refinement, before outputting twist command. Leave this as 1 because python too slow.
- `reset_nom_control_distance`: If a new goal is received and its distance from old goal exceeds this, then we reset nominal control.
- `N`: Number of rollouts for every control primitives. See `self.set_control_primitives()`. This must match the same length of that method returned list.
- `within_goal_distance`: Any state that lies within this distance about goal is considered at goal.
- `temperature` controls how mppi assigns weight to each control perturbation sample based on its cost.  Read MPPI nav2.
- `gamma`: Factor that penalizes large control change between iterations (not between timesteps). Read MPPI nav2.
- `track_width`, `v_max`:  `v_max` is the maximum robot/wheel linear velocity (in differential model, they're the same).  These two values are used to produce more realistic (v,w) limits.

- `recovery_w` refers to angular velocity of the robot during Recovery mode.

- `no_progress_time_limit` and `no_progress_dist`: If the robot exceeds time limit around an old position (staying within `no_progress_dist`), then it consider itself to be stucked and switches mode to `STOP`.  The user must supply goal again to start it up.

## Appendix

### Twist limit based on wheel speed

- $v$: robot's linear velocity.
- $w$: robot's angular velocity.
- $\phi_l, \phi_r$: wheel's angular velocities.
- $b$: distance between robot's center and wheel (half trackwidth).
- $r$: wheel's radius.
- $\phi_{max}$: wheel's maximum angular velocity.

Differential model forward kinematics:
$$
\begin{align*}
    v &= \frac{\phi_l + \phi_r}{2}r \\
    w &= \frac{\phi_r - \phi_l}{2b}r
\end{align*}
$$

From forward kinematics, derive inverse kinematics:
$$
\begin{align*}
    \phi_l &= \frac{v - bw}{r} \\
    \phi_r &= \frac{v + bw}{r}
\end{align*}
$$

Feasible $(v,w)$ space is then:
$$|v| + b|w| \leq r\phi_{max}$$

Given a command twist $(v,w)$. If it's not feasible, divide both by same constant $k$:
$$k = \frac{|v| + b|w|}{r\phi_{max}}$$

Note that this choice preserve path's curvature $v/w$ at the expense of time of completion.




