"""Evaluate a random policy over multiple independent episodes."""
import csv
from pathlib import Path
import numpy as np
from uav_environment import UAVObstacleEnv
from policies import RandomPolicy

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def main(num_episodes=100):
    results = []
    for episode in range(num_episodes):
        env = UAVObstacleEnv(seed=1000 + episode)
        policy = RandomPolicy(seed=2000 + episode)
        obs = env.reset(seed=1000 + episode)
        done = False
        while not done:
            obs, reward, done, info = env.step(policy.select_action(obs))
        results.append({
            "episode": episode + 1,
            "steps": env.steps,
            "return": env.total_reward,
            "collision": int(info["collision"]),
            "termination": info["termination"]
        })

    with (OUT / "random_batch.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    returns = np.array([r["return"] for r in results])
    steps = np.array([r["steps"] for r in results])
    collisions = np.array([r["collision"] for r in results])
    print(f"Episodes: {num_episodes}")
    print(f"Mean return: {returns.mean():.3f} +/- {returns.std(ddof=1):.3f}")
    print(f"Mean steps: {steps.mean():.2f}")
    print(f"Collision rate: {100*collisions.mean():.1f}%")
    print(f"Saved: {(OUT / 'random_batch.csv').resolve()}")

if __name__ == "__main__":
    main()
