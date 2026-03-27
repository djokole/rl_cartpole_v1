import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import DQN


def run_episode(model, env):
    obs, _ = env.reset()
    total_reward = 0.0
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated

    return total_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/best_model.zip"),
        help="Path to trained model (.zip)",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes")
    parser.add_argument(
        "--render",
        choices=["human", "none"],
        default="none",
        help="Render mode. Use 'human' only with a desktop display.",
    )
    args = parser.parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    render_mode = "human" if args.render == "human" else None
    env = gym.make("CartPole-v1", render_mode=render_mode)
    model = DQN.load(args.model_path)

    rewards = []
    for episode in range(args.episodes):
        reward = run_episode(model, env)
        rewards.append(reward)
        print(f"Episode {episode + 1}: reward={reward:.1f}")

    avg_reward = sum(rewards) / len(rewards)
    print(f"Average reward: {avg_reward:.2f}")
    env.close()


if __name__ == "__main__":
    main()
