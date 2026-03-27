from pathlib import Path

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor


def make_env(render_mode=None):
    return Monitor(gym.make("CartPole-v1", render_mode=render_mode))


def main():
    models_dir = Path("models")
    logs_dir = Path("logs")
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    train_env = make_env()
    eval_env = make_env()

    stop_callback = StopTrainingOnRewardThreshold(reward_threshold=475, verbose=1)
    eval_callback = EvalCallback(
        eval_env,
        callback_on_new_best=stop_callback,
        best_model_save_path=str(models_dir),
        log_path=str(logs_dir),
        eval_freq=5000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=1,
    )

    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=1e-3,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=500,
        exploration_fraction=0.2,
        exploration_final_eps=0.05,
        tensorboard_log=str(logs_dir),
        verbose=1,
    )

    total_timesteps = 100000
    model.learn(total_timesteps=total_timesteps, callback=eval_callback, progress_bar=True)
    model.save(models_dir / "cartpole_dqn_final")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
