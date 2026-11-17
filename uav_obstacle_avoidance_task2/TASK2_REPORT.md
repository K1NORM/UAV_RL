# Intermediate Task 2 Report
## Python Simulator for Vision-Based UAV Obstacle Avoidance

**Team:** Gunalan N (SC23B098), Rushuikesh Mamidala (SC23B021), Kanishk G (SC23B019), Chethan BN (SC23B093)

## 1. Objective

Intermediate Task 2 requires a Python simulator for the system controlled by a reinforcement-learning agent. The simulator must execute the system dynamics and produce sample paths under simple policies, including a random-action policy.

We implemented a standalone three-dimensional kinematic UAV simulator with cuboid obstacles, a discrete action interface, collision detection, a reward signal, episode termination, and trajectory logging.

## 2. Relation to the reference paper

Roghair et al. (2021) study vision-based UAV obstacle avoidance in AirSim. Their setup uses a 3D multirotor model, ten discrete actions, forward velocities of 0.6 m/s and 1.2 m/s, angular steering in increments of pi/6, and a maximum of 500 steps per episode. Collision terminates an episode and gives reward -10.

The present simulator retains the 3D navigation setting, ten-action interface, velocity scale, 500-step limit, and collision penalty. It is intentionally a simplified simulator: it uses kinematic position updates and geometric obstacles rather than AirSim flight dynamics, stereo images, object detection, and the paper's complete bounding-box-based reward calculation.

## 3. Environment model

The flight volume is bounded by x in [0, 30] m, y in [-10, 10] m, and z in [0, 8] m. The UAV begins at (1, 0, 2) m with heading zero. Obstacles are axis-aligned cuboids represented by their centre and half-dimensions.

The simulator state/observation contains normalized position, sine and cosine of yaw, and five normalized range probes at horizontal angular offsets -90, -45, 0, +45, and +90 degrees. This compact observation is a geometric proxy for local visual/depth information; it is not a rendered camera image.

## 4. Action space and dynamics

The action set has ten commands: slow forward, fast forward, yaw left, yaw right, climb, descend, climb-left, climb-right, descend-left, and descend-right. The yaw increment is pi/6 rad per step. The nominal forward speeds are 0.6 m/s and 1.2 m/s; vertical commands use 0.5 m per step.

For an action with forward speed v, yaw rate omega, vertical command vz, and time increment dt, the heading is updated and position is advanced using:

x(t+1) = x(t) + v cos(theta(t+1)) dt

y(t+1) = y(t) + v sin(theta(t+1)) dt

z(t+1) = z(t) + vz dt

A collision is detected when the UAV's collision radius intersects an obstacle or the flight-volume boundary. A collision ends the episode. Episodes also terminate after 500 steps.

## 5. Reward

The simulator uses a transparent shaped reward:

r(t) = Delta x(t) + 0.15 min(d_clear(t), 3) ,

where Delta x is forward progress and d_clear is the minimum geometric clearance from the UAV to the obstacles. A collision overrides this reward with -10.

This reward is a project-specific approximation. It is not numerically identical to the paper's reward, which includes bounding-box distance and bounding-box aspect-ratio penalty terms derived from detected people in the camera image. The distinction must be retained when comparing results.

## 6. Software organization and execution

- `uav_environment.py`: environment geometry, observation, action mapping, state transition, reward, collision detection, and termination.
- `policies.py`: random policy and a simple forward reference policy.
- `run_simulation.py`: runs one random-policy episode and writes a step log, 3D trajectory plot, and cumulative-reward plot.
- `run_batch.py`: runs 100 independently seeded random-policy episodes and reports summary statistics.

Install dependencies using `pip install -r requirements.txt`. Run `python run_simulation.py` for one sample path and `python run_batch.py` for repeated trials.

## 7. Sample execution and observations

In the recorded test run, one random-policy episode terminated after 5 steps due to collision, with a cumulative reward of -4.392. In a batch of 100 independently seeded episodes, the mean episode length was 10.02 steps, the mean return was -0.357 with a sample standard deviation of 6.346, and all episodes ended in collision.

These values are simulator verification results for the current obstacle layout and random policy, not performance claims about a trained RL agent. The 100% collision rate indicates that uniformly random actions are unsafe in this configuration and provides a baseline for later policy comparisons.

## 8. Limitations and next steps

The current simulator does not include aerodynamic dynamics, attitude controllers, camera rendering, stereo depth, a moving pedestrian, or a learned perception model. The obstacle layout and reward coefficients are fixed. The next development stage should add a deterministic baseline policy, test sensitivity to obstacle layouts and random seeds, and then interface one or more RL agents with the same environment API. Any algorithm comparison should use matched evaluation episodes and report uncertainty, not only a single mean.

## Reference

Roghair, J., Ko, K., Niaraki Asli, A. E., and Jannesari, A. (2021). *A Vision Based Deep Reinforcement Learning Algorithm for UAV Obstacle Avoidance*. arXiv:2103.06403v1.
