# Goal-Directed Vision-Based UAV Obstacle Avoidance with Soft Actor-Critic in AirSim

A reinforcement-learning project in which a quadrotor learns to fly to a randomly drawn goal point
through cluttered 3-D scenes **without colliding**, using only a front camera (RGB + depth) and its own
state estimate. The agent is **Soft Actor-Critic (SAC)** from Stable-Baselines3, trained with continuous
attitude-level control in **Microsoft AirSim** (Unreal Engine 4.27).


| Team member | Roll no. |
|---|---|
| Gunalan N | SC23B098 |
| Rushuikesh Mamidala | SC23B021 |
| Kanishk G | SC23B019 |
| Chethan BN | SC23B093 |
--

## Background

The starting point was the D3QN agent of Roghair *et al.* (2021), which steers a multirotor through cluttered
AirSim scenes with ten discrete actions. Our first attempt to reproduce it with a DDQN-style agent
**did not learn**: in the logged ~4.9 h run every episode ended in a collision (success rate 0 %, average
return about −10). We therefore moved to SAC with continuous control and, alongside it, changed the
environment (synchronised stepping, goal-conditioned reward, hardened collision logic). Because several
things changed at once, **no causal comparison between DDQN and SAC is claimed**.


| Aspect | Baseline (paper) | This project |
|---|---|---|
| Algorithm | D3QN, ε-greedy + special exploration | SAC, maximum-entropy exploration |
| Actions | 10 discrete primitives | 4-D continuous: roll, pitch, yaw rate, climb |
| Task | Maximise flight time / coverage | Reach a random goal, avoid collisions |
| Observation | Depth image | Dict: 4×64×64 RGB+depth image + 10-D vector |
| Reward | Bounding-box heuristic | Goal-progress, stall, time, jerk, proximity, soft-contact terms |
| Simulator clock | Free-running | Paused between steps; advanced by exactly `dt` |
| Throughput | 1 environment | N parallel AirSim instances (default 10) |

## Highlights

- **Gymnasium environment** (`AirSimEnv`) around AirSim with a dictionary observation and a continuous
  action interface sent straight to the flight controller (`moveByRollPitchYawrateZAsync`).
- **Automatic sign calibration** of API roll / pitch / yaw-rate at start-up, since sign conventions differ
  between AirSim builds.
- **Synchronised stepping:** the simulation is paused between steps and advanced by exactly `--dt` seconds
  with `simContinueForTime`, so the dynamics do not depend on machine load. (`--async-step` restores the old
  free-running behaviour.)
- **Anti-loiter reward:** retreating costs more than approaching earns, and a crash can never be cheaper
  than hovering until time-out.
- **Verified goal bank:** candidate goals are probed with depth images in five directions, so goals inside
  walls, trees or the ground are rejected. A new goal is drawn at the start of every episode.
- **Robust to foliage-heavy maps:** only *new* collisions count (time-stamp check), leaf/bush contacts are
  *soft* (penalty, not fatal), resets are rate-limited and retried, and RPC failures end the episode instead
  of killing the worker process.
- **Parallel training:** N AirSim/Unreal instances through `SubprocVecEnv`, resumable checkpoints and replay
  buffers, TensorBoard logging, and an optional live OpenCV dashboard.

## Repository layout

```
.
├── airsim_sac.py          # environment, dashboard, goal-bank builder, train / eval entry points
├── launch_airsim.py       # starts N Unreal/AirSim instances (referenced by the code; not shown here)
├── goals.json             # verified goal bank (one per map), created by --mode build-goals
├── goals_map.png          # top-view map of accepted/rejected goals
├── report.tex             # full implementation report (LaTeX)
├── presentation.tex       # Beamer slides (Stanford theme)
└── README.md
```

`airsim_sac.py` contains everything needed to train and evaluate. Start-up helpers, the quaternion
utilities, `AirSimEnv`, `Dashboard`, `EpisodeLogger` (SB3 callback), the goal-bank code and `train()` /
`evaluate()` all live in that one file.

## Requirements and installation

- **Python** 3.9+ (3.10/3.11 recommended)
- **AirSim** with Unreal Engine 4.27 (the last UE4 release supported by the AirSim plugin)
- A GPU is strongly recommended for both Unreal rendering and SAC updates. The code uses CUDA automatically
  if available.

```bash
pip install numpy msgpack-rpc-python
pip install airsim opencv-python torch tensorboard stable-baselines3 gymnasium
```

> The `airsim` Python package expects `msgpack-rpc-python`, so install `numpy` and `msgpack-rpc-python`
> **before** `airsim`.

Memory: the Dict replay buffer stores a 4×64×64 `uint8` image for both the observation and next observation,
about 33 kB per transition, so the default 20 000-transition buffer needs roughly 0.65 GB of RAM.

## AirSim setup

1. Run the Unreal environment (**Blocks** for stage 1, **Neighborhood** for stage 2) with an AirSim
   `settings.json` that selects the multirotor vehicle type and gives it a front camera named `"0"`.
2. Keep the camera resolution small. It is down-sampled to 64×64 anyway, and larger sizes only slow
   rendering.
3. Start **one instance per environment**. Instance *i* must listen on RPC port `41451 + i`
   (e.g. 41451 … 41460 for `--n-envs 10`). `launch_airsim.py` starts them.
4. For foliage-heavy maps, if Unreal still crashes on contact, set collision on the leaf/foliage meshes to
   *No Collision* in the Unreal editor.

AirSim uses a North-East-Down (NED) world frame: `x` north, `y` east, `z` **down**. A goal with `z = -5`
is five metres above the origin. All goals and the start point `(0, 0, -2)` use this frame.

## Quick start

All commands run from the repository root. Start the AirSim instance(s) first.

**0. Build a verified goal bank** (one instance only; run once per map):

```bash
python airsim_sac.py --mode build-goals --n-goals 200 --goal-box 20 90 -40 40 -10 -2
```

`--goal-box` is `XMIN XMAX YMIN YMAX ZMIN ZMAX` in NED metres (the example samples 20–90 m north, ±40 m east
and 2–10 m above the start). Output: `goals.json` and `goals_map.png` (accepted points green, rejected red).
Add `--verify-fly` for an additional (slow) straight-line flight check of every accepted goal.

**1. Train:**

```bash
python airsim_sac.py --mode train --goal-file goals.json --n-envs 10 \
    --max-ep-time 60 --goal-radius 3.0 --dashboard
```

Fixed goal instead of a bank:

```bash
python airsim_sac.py --mode train --goal 60 10 -3 --n-envs 10 --max-ep-time 60 --goal-radius 3.0
```

Resume an earlier run:

```bash
python airsim_sac.py --mode train --goal-file goals.json --n-envs 10 --max-ep-time 60 \
    --goal-radius 3.0 --resume --extra-steps 100000 --dashboard
```

Press **Ctrl+C once** to stop and wait for the `saved …` line. Pressing `q` or `Esc` in the dashboard
window also stops training cleanly (it creates the `STOP_TRAINING` file).

**2. Evaluate** on all environments in parallel (`--eval-eps` is episodes *per environment*):

```bash
python airsim_sac.py --mode eval --goal-file goals.json --n-envs 10 --eval-eps 5 \
    --max-ep-time 60 --goal-radius 3.0 --ckpt sac_airsim.zip --deterministic --eval-timeout 900
```

**3. Monitor:**

```bash
tensorboard --logdir runs
```

**Choosing the episode time.** Use about 2 × (farthest goal distance / realistic cruise speed):
~90 m at ~3 m/s gives ~60 s, i.e. 200 steps at `--dt 0.3`. Use the **same** `--max-ep-time`, `--dt` and
`--goal-radius` in training and evaluation.

## Two-stage training (Blocks → Neighborhood)

Training is a curriculum across **environments**. The same agent is trained first in the simple Blocks map
and then continues, with its weights, in the cluttered Neighborhood map.

```bash
# ---- stage 1: Blocks
python airsim_sac.py --mode build-goals --goals-out goals_blocks.json --n-goals 200 --goal-box ...
python airsim_sac.py --mode train --goal-file goals_blocks.json --n-envs 10 \
    --max-ep-time 60 --goal-radius 3.0 --dashboard

# ---- stage 2: switch the Unreal map to Neighborhood, restart the AirSim instances
python airsim_sac.py --mode build-goals --goals-out goals_neighborhood.json --n-goals 250 --goal-box ...
python airsim_sac.py --mode train --goal-file goals_neighborhood.json --n-envs 10 \
    --max-ep-time 60 --goal-radius 3.0 --resume --extra-steps N2 --dashboard
```

What is carried over: actor, both critics, target networks and the learned entropy coefficient. What is
**not**: the goal bank. Goals are map-specific NED coordinates, so build a new bank on each map.

> **Replay-buffer caveat.** The buffer file name encodes the reward version and stepping mode but **not the
> map**. A Blocks buffer would therefore be reloaded into the Neighborhood run. Move or delete
> `sac_airsim_buffer_r2_sync.pkl` before starting stage 2 if you want a fresh buffer (the script then repeats
> the random-action warm-up).

## Environment details

### Observation (`gymnasium.spaces.Dict`)

| Key | Shape / type | Content |
|---|---|---|
| `image` | `(4, 64, 64)` `uint8` | RGB (area-resized) + depth (clipped to 20 m, scaled to 8 bits, ≈0.078 m resolution) |
| `vec` | `(10,)` `float32` in [−1, 1] | see below |

| Index | Content | Normalisation |
|---|---|---|
| 0–2 | Unit vector to the goal in the **yaw-aligned body frame** (front, right, down) | unit length |
| 3 | Distance to goal | `min(d, 100) / 100` |
| 4–6 | Body-frame velocity | `/ 4 m/s`, clipped |
| 7–8 | Roll, pitch | `/ (π/4)`, clipped |
| 9 | Altitude above start plane (`−z`) | `/ 30 m`, clipped |

The goal direction uses a yaw-only frame, so it does not change when the vehicle tilts to accelerate.

### Action (`Box[-1, 1]^4`)

| Index | Meaning | Scale |
|---|---|---|
| 0 | Roll (+ = bank right) | `± 18°` |
| 1 | Pitch (+ = forward tilt / nose down, accelerates) | `± 18°` |
| 2 | Yaw rate (+ = turn right) | `± 1 rad/s` |
| 3 | Climb (+ = up), converted to an altitude target | `± 1.5 m` lead, limited to `[−30, −0.5]` m NED |

Actions pass through a first-order low-pass filter (`ACT_SMOOTH = 0.6`) before being sent to the flight
controller. Attitude-level control is deliberate: it exposes real vehicle agility at the cost of needing
more samples than a velocity-command interface.

### Synchronised stepping

Each `step()` queues the command (held for 5 s so it survives the pause), waits 5 ms, calls
`simContinueForTime(dt)`, then reads state, images and collision info from the frozen world. Exactly `dt`
(default 0.3 s) of simulated time elapses per step regardless of wall-clock cost. The replay buffer is tagged
with the stepping mode so transitions from the two modes are never mixed.

### Termination

| Outcome | Condition | Signal |
|---|---|---|
| Goal reached | distance ≤ `--goal-radius` | terminated, +10 |
| Crash | new hard collision (or more than `--max-soft-hits` soft ones) | terminated |
| Flip | \|roll\| or \|pitch\| > 70° | terminated, treated as a crash |
| Time-out | `max_ep_steps` reached | **truncated** (value still bootstraps) |

### Collision and robustness logic

- **Only new collisions count.** AirSim's `has_collided` flag is sticky. The environment compares the
  collision time stamp with a baseline taken at reset.
- **Soft contacts.** Objects whose name contains any `--soft-names` string (default `leaf leaves foliage
  bush hedge`) cost `--w-soft` per step and only end the episode after `--max-soft-hits` such steps.
- **Rate-limited reset.** At least 2 s between resets, 0.5 s settle delay, up to `--reset-retries` retries
  with reconnect.
- **RPC failures** end the episode as truncated with zero reward and `info["rpc_error"] = True`.

### Goal bank

`--mode build-goals` teleports a paused vehicle to random points inside `--goal-box` (at least
`--min-goal-dist` from the start) and renders depth in four headings plus straight down. A point is accepted
only if the 2nd-percentile depth is at least `--clearance` (3 m) horizontally and `--ground-clear` (1.5 m)
below, and no new collision was registered. This guarantees local free space, **not** that a collision-free
path exists.

### Live dashboard

`--dashboard` opens an OpenCV window for environment 0 with top and side trajectory views, RGB and
colour-coded depth feeds, pose and quaternion, measured and commanded attitude, body velocity, clearance
ahead, reward terms, an artificial horizon, and the four action channels as bars. It does not influence
learning.

## Reward function

For non-crash steps (defaults in brackets, all overridable on the command line):

```
r = - w_time                                   (0.03)
    - w_smooth * ||a_t - a_{t-1}||^2           (0.01)
    - w_soft   * [soft hit]                    (0.3)
    + k_prog * ( progress            if progress > 0
                 retreat_mult*progress otherwise )         (0.1, 1.5)
    - w_stall * clip((v_min - closing_speed) / v_min, 0, 1)   (0.05, 1.0 m/s)
    - fade * w_prox * max(0, (safe_dist - clearance) / safe_dist)   (0.1, 3.0 m)
    + r_goal * [reached]                       (+10)
```

`progress = d_{t-1} - d_t`; `clearance` is the 5th percentile of depth in the central third of the image;
`fade` falls from 1 to 0 as the vehicle gets within `--prox-fade` (4 m) of the goal sphere so a goal near an
obstacle remains reachable.

**Crash penalty:**

```
r_crash = min( r_collide, -(w_time + w_stall) * remaining_steps )
```

A fixed −10 would make crashing cheaper than idling for 200 steps (≈ −16). The `min` guarantees a crash is
never better than hovering until time-out. This reward is a shaping **heuristic**, not a policy-invariant
potential-based shaping (the retreat multiplier breaks the potential-difference form).

## Command-line reference

Run `python airsim_sac.py --help` for the full list. Main options:

| Option | Default | Meaning |
|---|---|---|
| `--mode` | `train` | `train`, `eval` or `build-goals` |
| `--ip`, `--port` | `127.0.0.1`, `41451` | host and RPC port of env 0 (env *i* uses port + *i*) |
| `--n-envs` | `1` | number of parallel AirSim instances |
| `--utd` | `1.0` | gradient updates per collected transition (`gradient_steps = n_envs × utd`) |
| `--goal`, `--goal-file` | none | fixed goal (NED m) or random goal bank |
| `--goal-radius` | `2.0` | success radius in m (3.0 recommended) |
| `--dt` | `0.3` | simulated seconds per step |
| `--max-ep-steps`, `--max-ep-time` | `250`, `0` | episode limit; time (sim s) overrides steps |
| `--async-step` | off | free-running simulator instead of synchronised |
| `--total-steps`, `--extra-steps` | `200000`, `0` | training length; `--extra-steps` with `--resume` |
| `--buffer`, `--warmup` | `20000`, `2000` | replay size, random warm-up steps (all envs) |
| `--batch`, `--lr` | `64`, `3e-4` | minibatch size, learning rate |
| `--gamma`, `--tau`, `--ent-coef` | `0.99`, `0.005`, `auto` | discount, target update, entropy coefficient |
| `--k-prog`, `--retreat-mult` | `0.1`, `1.5` | progress reward and retreat multiplier |
| `--w-time`, `--w-stall`, `--v-min` | `0.03`, `0.05`, `1.0` | time cost, stall cost, min closing speed |
| `--w-prox`, `--safe-dist`, `--prox-fade` | `0.1`, `3.0`, `4.0` | proximity cost, distance, fade range near goal |
| `--w-smooth`, `--w-soft` | `0.01`, `0.3` | jerk and soft-contact costs |
| `--r-collide`, `--r-goal` | `-10`, `10` | crash penalty (lower bound), goal bonus |
| `--soft-names`, `--max-soft-hits` | foliage names, `8` | soft-contact object names and cap |
| `--reset-retries`, `--rpc-timeout` | `3`, `60` | reset retries, RPC time-out (s) |
| `--eval-eps`, `--deterministic` | `5`, off | episodes per env; use the mean action |
| `--eval-timeout`, `--eval-csv` | `0`, `eval_log.csv` | wall-clock limit (0 = off), results file |
| `--resume` | off | continue from `--ckpt` and its matching replay buffer |
| `--no-calib`, `--pitch-sign`, `--roll-sign`, `--yaw-sign` | off, `0` | skip / override sign calibration (0 = auto) |
| `--dashboard` | off | live OpenCV dashboard for env 0 |
| Goal builder: `--goals-out`, `--n-goals`, `--max-tries`, `--goal-box`, `--min-goal-dist`, `--clearance`, `--ground-clear`, `--verify-fly`, `--fly-speed`, `--fly-timeout`, `--seed` | see `--help` | goal-bank construction |

## Output files

| File | Content |
|---|---|
| `goals.json`, `goals_map.png` | verified goal bank and a top-view map of accepted/rejected points |
| `sac_airsim.zip` | latest model checkpoint (saved every 5 000 steps and on exit) |
| `sac_airsim_best.zip` | checkpoint at the best episode return so far |
| `sac_airsim_prev.zip` | backup of the model made before a resumed run |
| `sac_airsim_buffer_r2_sync.pkl` | replay buffer tagged with reward version 2 and synchronised stepping |
| `train_log.csv` | per-episode training log (`episode, total_steps, ep_steps, ep_reward, collided, reached`) |
| `eval_log.csv` | per-episode evaluation results (`env, episode, outcome, steps, reward, final_dist, hit`) |
| `runs/` | TensorBoard logs |
| `STOP_TRAINING` | flag file created by the dashboard to stop training |

TensorBoard scalars: `episode/reward_avg20`, `episode/success_rate20`, `episode/collided`,
`episode/length`, `episode/final_goal_dist`, `episode/soft_hits`, `timing/sim_dt` (should equal `--dt`),
`timing/wall_dt`, `timing/speed`, plus SB3's `train/*` (critic loss, actor loss, entropy coefficient).

Evaluation classifies each episode as `reached`, `crashed`, `timeout` or `rpc_error` and prints
success / crash / time-out rates, mean return and mean steps.

## Results

All numbers come from a **single training run** (`sac_6`, 117 456 steps, ≈1.2 days wall-clock, 10 parallel
instances), read from smoothed TensorBoard values at the last logged step. Treat them as indicative, not
conclusive.

| | DDQN attempt | SAC (final) |
|---|---|---|
| Action space | discrete (5 actions) | continuous, 4-D |
| Run length | ≈ 4.9 h | 117 456 steps (≈ 1.2 days) |
| Final return / success | ≈ −10 / 0 % | ≈ 21.7 / ≈ 94 % |
| Crash rate | 100 % | ≈ 0 (collision flag 0 at last step) |

The comparison is not controlled: the two attempts differ in action space, reward, stepping mode and task.
The trained policy flies smooth, direct paths to goals in both Blocks and Neighborhood. The Neighborhood
goal bank contains 250 verified goals (193 further candidates were rejected). Training curves, diagnostics
and trajectory screenshots are in the report.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `confirmConnection` hangs | The AirSim instance for that port is not running. Check ports `41451 … 41451+N−1`. |
| Controls feel inverted | Sign calibration was inconclusive (a message is printed). Pass `--pitch-sign/--roll-sign/--yaw-sign` explicitly. |
| Every episode ends immediately | A stale collision flag. The new-collision logic should prevent this; check that you are on this version of the script. |
| Unreal crashes on foliage or after many resets | Set *No Collision* on leaf/foliage meshes; keep the default reset rate limit; reduce `--n-envs` or camera resolution. |
| `timing/sim_dt` ≠ `--dt` | You are in `--async-step` mode, or the simulator is not paused. |
| Resumed run behaves oddly after a map change | Stale replay buffer from the other map. Delete `sac_airsim_buffer_r2_sync.pkl`. |
| `replay buffer unreadable` | An interrupted save. The script ignores it and warms up again; the atomic temp-file save avoids 0-byte buffers. |
| Dashboard does not open | No display available. It disables itself automatically; training continues. |

## Limitations and future work

**Limitations:** simulation only (ideal camera, idealised SimpleFlight controller); two maps with bounded
goal boxes; static scenes only; 64×64 input may miss thin obstacles such as wires; a dozen hand-tuned reward
coefficients; one training run, no multi-seed statistics; the baseline's exploration schemes were not
reproduced, so there is no direct quantitative comparison with the paper.

**Future work:** SAC with cheap intrinsic motivation (latent forward model / RND); a U-Net perception module
evaluated over several seeds; frame stacking or optical flow for dynamic obstacles; a safety layer
(depth-threshold filter or control barrier function); domain randomisation for sim-to-real; SAC vs. TD3 vs.
PPO under the same interface; embedded deployment and latency study.

## References

1. J. Roghair, K. Ko, A. E. Niaraki Asli, A. Jannesari, "A Vision Based Deep Reinforcement Learning Algorithm for UAV Obstacle Avoidance," arXiv:2103.06403, 2021.
2. T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor," ICML 2018.
3. T. Haarnoja *et al.*, "Soft Actor-Critic Algorithms and Applications," arXiv:1812.05905, 2018.
4. A. Raffin *et al.*, "Stable-Baselines3: Reliable Reinforcement Learning Implementations," JMLR 22(268), 2021.
5. S. Shah, D. Dey, C. Lovett, A. Kapoor, "AirSim: High-Fidelity Visual and Physical Simulation for Autonomous Vehicles," Field and Service Robotics, 2018.
6. M. Towers *et al.*, "Gymnasium: A Standard Interface for Reinforcement Learning Environments," arXiv:2407.17032, 2024.
7. V. Mnih *et al.*, "Human-level control through deep reinforcement learning," Nature 518, 2015.
8. A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations," ICML 1999.
9. Y. Bengio *et al.*, "Curriculum learning," ICML 2009.
10. O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015.

## Acknowledgements and license

Built as a course project at IIST. No license has been chosen yet; add a `LICENSE` file before making the
repository public. AirSim, Unreal Engine, Stable-Baselines3 and Gymnasium are subject to their own licenses.
