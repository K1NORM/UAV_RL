"""Run one random-policy episode and save trajectory/reward outputs."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from uav_environment import UAVObstacleEnv
from policies import RandomPolicy

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def cuboid_faces(center, half):
    cx, cy, cz = center
    hx, hy, hz = half
    x = [cx-hx, cx+hx]
    y = [cy-hy, cy+hy]
    z = [cz-hz, cz+hz]
    v = np.array([[x[i], y[j], z[k]]
                  for i in range(2) for j in range(2) for k in range(2)])
    return [[v[q] for q in ids] for ids in
            ([0,1,3,2], [4,5,7,6], [0,1,5,4],
             [2,3,7,6], [0,2,6,4], [1,3,7,5])]

def main():
    env = UAVObstacleEnv(seed=7)
    policy = RandomPolicy(seed=11)
    obs = env.reset(seed=7)
    rows = []
    done = False

    while not done:
        action = policy.select_action(obs)
        obs, reward, done, info = env.step(action)
        rows.append({
            "step": info["steps"], "action": action,
            "action_name": info["action_name"],
            "x": env.position[0], "y": env.position[1], "z": env.position[2],
            "reward": reward, "clearance": info["clearance"],
            "collision": info["collision"], "termination": info["termination"]
        })

    with (OUT / "random_episode.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    path = np.asarray(env.path)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(path[:,0], path[:,1], path[:,2], linewidth=2, label="Random-policy UAV path")
    ax.scatter(*path[0], marker="o", s=60, label="Start")
    ax.scatter(*path[-1], marker="x", s=70, label="Final position")
    for ob in env.obstacle_geometry():
        faces = cuboid_faces(ob.center, ob.half_size)
        ax.add_collection3d(Poly3DCollection(faces, alpha=0.25))
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
           title="UAV trajectory under a random policy")
    ax.set_xlim(0, 30); ax.set_ylim(-10, 10); ax.set_zlim(0, 8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "random_trajectory.png", dpi=200)
    plt.close(fig)

    steps = [r["step"] for r in rows]
    rewards = [r["reward"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, np.cumsum(rewards))
    ax.set(xlabel="Step", ylabel="Cumulative reward",
           title="Cumulative reward during one random-policy episode")
    ax.grid(True, alpha=0.3); fig.tight_layout()
    fig.savefig(OUT / "cumulative_reward.png", dpi=200)
    plt.close(fig)

    print("Episode complete")
    print(f"Steps: {len(rows)}")
    print(f"Total reward: {sum(rewards):.3f}")
    print(f"Termination: {rows[-1]['termination']}")
    print(f"Collision: {rows[-1]['collision']}")
    print(f"Saved outputs in: {OUT.resolve()}")

if __name__ == "__main__":
    main()
