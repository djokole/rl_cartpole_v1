# CartPole-v1 First RL Project

This is a small starter reinforcement learning project for the Gymnasium `CartPole-v1` environment (inverted pendulum).

## What is CartPole?

You control a cart moving left or right.
The goal is to keep the pole balanced upright for as long as possible.

- Action space: `0` (left), `1` (right)
- Observation: cart position/velocity and pole angle/angular velocity
- Reward: `+1` for every step the pole stays up
- Episode ends when pole falls, cart goes out of bounds, or max steps reached

## Project files

- `train.py` trains a DQN agent and saves model files
- `play.py` loads a trained model and runs episodes with rendering
- `requirements.txt` project dependencies

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python3 train.py
```

Outputs:

- Best model: `models/best_model.zip`
- Final model: `models/cartpole_dqn_final.zip`
- Logs: `logs/`

## Watch the trained agent

```bash
python3 play.py --model-path models/best_model.zip --episodes 5 --render human
```

Headless evaluation:

```bash
python3 play.py --model-path models/best_model.zip --episodes 20 --render none
```

## Docker

Build image:

```bash
docker build -t cartpole-rl .
```

Train in container:

```bash
docker run --rm -it -v "$(pwd):/app" cartpole-rl python train.py
```

Headless evaluation in container:

```bash
docker run --rm -it -v "$(pwd):/app" cartpole-rl python play.py --model-path models/best_model.zip --episodes 20 --render none
```

Using Docker Compose:

```bash
docker compose up --build
docker compose run --rm cartpole python play.py --model-path models/best_model.zip --episodes 20 --render none
```

## Next ideas

- Increase/decrease `total_timesteps` in `train.py`
- Tune DQN hyperparameters
- Try PPO (`stable_baselines3.PPO`) and compare rewards
