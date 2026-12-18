# Drone Racing RL

Train a quadrotor to fly through gates in a custom 3D simulator. The agent uses Proximal Policy Optimization (PPO) with continuous actions and adaptive sampling.

## Run locally

Use Python 3.10 or newer. From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "matplotlib>=3.7" "numpy>=1.24" "pygame>=2.5" "torch>=2.1" "pytest>=8"
python -m pytest
```

## Train a policy

For a fresh run, set `LOAD_MODEL = False` in `config.py`. Then run `python train.py` from the repository root.

Training runs without rendering by default. To watch a rollout every ten episodes, set `RENDER_TRAINING = True` and leave `RENDER_EVERY_N_EPISODES = 10`.

Checkpoints are stored in `saved_models/`. To resume, set `LOAD_MODEL = True` and point `LOAD_MODEL_PATH` to a compatible checkpoint. The default path selects the best checkpoint for the configured format version.

## Explore the implementation

- [Simulator](physics_env/) contains the quadrotor dynamics, collision handling, course geometry and renderer.
- [Environment](env.py) connects the simulator to the learning loop.
- [Agent](agent.py) and [model](model.py) implement the learning algorithm and neural networks.
- [Tests](tests/) include deterministic physics scenarios. Run `python -m pytest -m benchmark` to select the longer benchmarks.
