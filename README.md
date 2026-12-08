# Smart Traffic DQN

![Smart Traffic RL Dashboard](docs/dashboard.png)

*Fixed-time traffic control versus Shared Double DQN after 30 training epochs, using identical traffic arrivals. In this snapshot, the trained model reduces average waiting time by 58.2% and increases vehicle throughput by 9.4%.*

Train a reinforcement learning agent to control four connected traffic lights. Watch two synchronized simulations with identical arrivals and compare how many vehicles stop, how long they wait, and how many leave the network.

Each intersection uses the same **Double DQN** to choose whether to hold or switch its green direction. The simulator enforces signal timing. The browser dashboard lets you train a few epochs at a time, replay decisions, and compare saved models against fixed timing and a queue-based rule.

[Dashboard guide](docs/dashboard.md) · [Learning algorithm and metrics](docs/method.md) · [Command-line reference](docs/cli.md)

<details>
<summary>View the dashboard before training</summary>

![Dashboard at startup with synchronized maps, training controls, and evaluation charts](docs/startup.png)

</details>

## Quick start

If the dependencies are already installed, run this command from the repository root.

```sh
python run.py panel
```

Keep the terminal open. The dashboard opens in your browser and runs locally. If needed, open the URL printed in the terminal. Use **Exit** or Ctrl+C to stop the server.

### Fresh installation

Use 64-bit Python 3.11. The reference interpreter is Python 3.11.7. On Windows, open PowerShell in the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt "torch==2.15.0+cpu"
python run.py panel
```

On Linux, use the following commands.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "torch==2.15.0+cpu"
python run.py panel
```

For the CUDA 13.2 PyTorch build, substitute `python -m pip install -r requirements-cu132.txt` for the installation command. Both builds run this project on the CPU. If you already have a compatible PyTorch build, `python -m pip install -r requirements.txt` accepts it. Use `python -m pip check` to check the environment.

### Alternative CPU setup

The test suite also runs on Linux with Python 3.12 and PyTorch 2.6.0 CPU. If the default wheel is unavailable, use these commands in a fresh environment.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/common.txt
python run.py panel
```

## First experiment

1. **Observe.** Both maps start with fixed-time signals. Playback runs without training.
2. **Train.** Enter the number of additional epochs and select **Train**. Watch reward, loss, and exploration as episodes finish.
3. **Compare.** The right map follows the latest completed epoch. Select **Untrained DQN** on the left to isolate the effect of learning, or choose **Fixed time**, **Queue rule**, or a saved epoch.
4. **Evaluate.** Use full runs across matched seeds to judge performance. Check lower waiting time alongside higher throughput. Try fresh seeds and demand levels after selecting a model.
5. **Continue or export.** Train additional epochs, load a checkpoint, or export per-run results as CSV.

Checkpoints and metrics are saved under `outputs/`. Load only trusted checkpoints. The repository contains no trained weights.

## Other entry points

| Command | Purpose |
| --- | --- |
| `python run.py simulate` | Watch the standalone traffic simulator. |
| `python run.py panel --pygame` | Use the desktop training panel. |
| `python run.py compare --episodes 5` | Compare baseline controllers without training. |
| `python run.py --help` | List commands for training, evaluation, playback, and plotting. |
| `python -m pytest -q` | Run the automated tests using temporary data. |

## Repository map

| Location | Purpose |
| --- | --- |
| `run.py`, `configs/`, `utils/` | CLI, configuration validation, and per-run file handling |
| `environment/` | Vehicles, signal transitions, arrival streams, network physics, observations, and Gymnasium API |
| `agent/`, `training/` | Q-network, experience replay, optimizer updates, training loop, and checkpoints |
| `evaluation/` | Baseline policies, paired evaluation, reports, and playback setup |
| `visualization/` | Local browser dashboard in `web/`, Pygame views and Matplotlib charts |
| `tests/` | Signal timing, traffic invariants, Gymnasium contract, replay, checkpoints, CLI workflows, and window controls |
| `docs/` | Dashboard walkthrough, algorithm, metrics, and command examples |

## Scope

This is an educational traffic simulation with straight routes, discrete time, and synthetic arrivals. Performance depends on the demand pattern and evaluation seeds. The project does not operate real signals.
