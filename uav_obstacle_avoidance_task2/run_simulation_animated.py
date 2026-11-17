"""Run one random-policy episode, save outputs, and animate the 3D UAV path.

Run from the project directory:
    py run_simulation.py

The animation is a replay of the episode after the policy has generated it.
It does not change the environment dynamics or reward calculations.
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from uav_environment import UAVObstacleEnv
from policies import RandomPolicy

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# Set False if you only want the saved PNG/CSV outputs.
SHOW_ANIMATION = True
FRAME_INTERVAL_MS = 450


def cuboid_faces(center, half):
    cx, cy, cz = center
    hx, hy, hz = half
    x = [cx - hx, cx + hx]
    y = [cy - hy, cy + hy]
    z = [cz - hz, cz + hz]
    v = np.array([
        [x[i], y[j], z[k]]
        for i in range(2) for j in range(2) for k in range(2)
    ])
    return [[v[q] for q in ids] for ids in
            ([0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4],
             [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5])]


def draw_obstacles(ax, env):
    for ob in env.obstacle_geometry():
        faces = cuboid_faces(ob.center, ob.half_size)
        shape = Poly3DCollection(
            faces, alpha=0.28, edgecolor="black", linewidth=0.5
        )
        ax.add_collection3d(shape)


def configure_axes(ax, env, title):
    ax.set(
        xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
        title=title
    )
    ax.set_xlim(env.world_min[0], env.world_max[0])
    ax.set_ylim(env.world_min[1], env.world_max[1])
    ax.set_zlim(env.world_min[2], env.world_max[2])
    ax.view_init(elev=25, azim=-60)
    ax.legend(loc="upper left")


def save_static_trajectory(env, path, collision):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(path[:, 0], path[:, 1], path[:, 2],
            linewidth=2, label="UAV trajectory")
    ax.scatter(*path[0], marker="o", s=65, label="Start")
    ax.scatter(*path[-1], marker="x", s=80,
               color="red" if collision else "green",
               label="Last position")
    draw_obstacles(ax, env)
    configure_axes(ax, env, "UAV trajectory under a random policy")
    fig.tight_layout()
    fig.savefig(OUT / "random_trajectory.png", dpi=200)
    plt.close(fig)


def show_animation(env, path, collision, termination):
    """Replay the recorded trajectory as a moving 3D UAV marker."""
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    draw_obstacles(ax, env)

    # Full path is revealed progressively during the replay.
    trail, = ax.plot([], [], [], linewidth=2, label="Flight path")
    drone, = ax.plot([], [], [], marker="o", markersize=9,
                     linestyle="None", label="UAV")
    start = ax.scatter(*path[0], marker="o", s=55, label="Start")
    status = ax.text2D(0.03, 0.95, "", transform=ax.transAxes)

    configure_axes(ax, env, "Animated UAV obstacle-avoidance episode")

    def update(frame):
        current = path[:frame + 1]
        trail.set_data(current[:, 0], current[:, 1])
        trail.set_3d_properties(current[:, 2])

        point = path[frame]
        drone.set_data([point[0]], [point[1]])
        drone.set_3d_properties([point[2]])

        if frame == len(path) - 1:
            result = "COLLISION" if collision else termination.upper()
            status.set_text(
                f"Step: {frame} / {len(path) - 1}    Episode result: {result}"
            )
            drone.set_color("red" if collision else "green")
        else:
            status.set_text(f"Step: {frame} / {len(path) - 1}")
            drone.set_color("tab:blue")

        return trail, drone, status

    animation = FuncAnimation(
        fig, update, frames=len(path), interval=FRAME_INTERVAL_MS,
        blit=False, repeat=False
    )
    # Keep a reference alive until plt.show() finishes.
    fig._uav_animation = animation
    plt.tight_layout()
    plt.show()


def main():
    env = UAVObstacleEnv(seed=7)
    policy = RandomPolicy(seed=11)
    obs = env.reset(seed=7)
    rows = []
    done = False
    last_info = {"collision": False, "termination": "unknown"}

    while not done:
        action = policy.select_action(obs)
        obs, reward, done, info = env.step(action)
        last_info = info
        rows.append({
            "step": info["steps"],
            "action": action,
            "action_name": info["action_name"],
            "x": env.position[0],
            "y": env.position[1],
            "z": env.position[2],
            "reward": reward,
            "clearance": info["clearance"],
            "collision": info["collision"],
            "termination": info["termination"],
        })

    with (OUT / "random_episode.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    path = np.asarray(env.path)
    collision = bool(last_info["collision"])
    termination = last_info["termination"]

    # Keep the original static trajectory and cumulative reward outputs.
    save_static_trajectory(env, path, collision)

    steps = [r["step"] for r in rows]
    rewards = [r["reward"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, np.cumsum(rewards))
    ax.set(xlabel="Step", ylabel="Cumulative reward",
           title="Cumulative reward during one random-policy episode")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cumulative_reward.png", dpi=200)
    plt.close(fig)

    print("Episode complete")
    print(f"Steps: {len(rows)}")
    print(f"Total reward: {sum(rewards):.3f}")
    print(f"Termination: {termination}")
    print(f"Collision: {collision}")
    print(f"Saved outputs in: {OUT.resolve()}")

    if SHOW_ANIMATION:
        print("Opening 3D animation. Close the plot window to finish.")
        show_animation(env, path, collision, termination)


if __name__ == "__main__":
    main()
