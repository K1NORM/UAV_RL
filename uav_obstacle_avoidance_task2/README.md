# UAV Obstacle Avoidance — Task 2 Simulator

## What this is
A lightweight, standalone Python 3D kinematic simulator for the course project's
Task 2. It models a UAV moving through a bounded 3D volume containing cuboid
obstacles. It supports ten discrete commands, a random policy, collision
termination, reward calculation, trajectory plots, and batch evaluation.

This is a simplified project simulator. It does not reproduce AirSim's flight
physics, stereo camera, object detector, D3QN, or the paper's exact perception
pipeline. The reward is a documented simulator-specific approximation because
the paper's bounding-box terms require visual detections.

## 1. Create and activate a virtual environment (Windows PowerShell)
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Run one random-policy episode
```powershell
python run_simulation.py
```
Expected files:
- `outputs/random_episode.csv`
- `outputs/random_trajectory.png`
- `outputs/cumulative_reward.png`

## 3. Run 100 random-policy episodes
```powershell
python run_batch.py
```
Expected file:
- `outputs/random_batch.csv`

## 4. Execution order
1. `uav_environment.py` — environment, state, actions, dynamics, reward, collision.
2. `policies.py` — random and simple forward policies.
3. `run_simulation.py` — one episode and plots.
4. `run_batch.py` — repeated episodes and summary statistics.

## Important interpretation
A random-policy run is a simulator verification, not evidence that an RL agent
has learned obstacle avoidance. Use the CSV and plots to inspect movement,
termination, and reward. Record the software versions and machine details when
reporting measured results.
