# Command line and desktop controls

[Project home](../README.md) · [Browser dashboard](dashboard.md) · [Algorithm and metrics](method.md)

Run these commands from the repository root. Use `python run.py MODE --help` for the flags supported by each command. For the interactive desktop panel, run `python run.py panel --pygame`.

## Run the simulator first

```bash
python run.py simulate
python run.py simulate --scenario dynamic --seed 42 --simulation-speed 2
python run.py simulate --controller queue --no-render --max-steps 350
```

`python run.py` also launches the visual simulator. The fixed-time controller is the default. Select `--controller random` or `--controller queue` to change it. Headless simulation prints traffic statistics and finishes at the configured horizon.

## Train when ready

The standalone training command uses balanced arrivals, 5 epochs, 5 episodes per epoch, and 350 simulation steps per episode. Run it headless for speed. A smaller run can check your local setup. Its score alone is a poor indicator of the final policy's quality.

```bash
python run.py train --epochs 2 --episodes-per-epoch 3 --no-render
python run.py train --no-render
python run.py train --render --simulation-speed 8
```

Each command starts an independent experiment. The terminal prints its unique output and checkpoint directories. To train on all four traffic patterns, start a separate run using the mixed configuration.

```bash
python run.py train --config configs/mixed.yaml --no-render
```

In the following examples, replace `RUN_DIR` with the actual directory printed during training, such as `outputs/train_...`. Quote paths containing spaces. The playback example assumes that epoch 2 has been saved.

```bash
python run.py playback --checkpoint RUN_DIR/checkpoints/dqn_epoch_002.pt --scenario dynamic --seed 100
python run.py evaluate --checkpoint RUN_DIR/checkpoints/latest.pt --scenario balanced --episodes 5
python run.py compare --checkpoint RUN_DIR/checkpoints/dqn_epoch_001.pt RUN_DIR/checkpoints/latest.pt --episodes 5
python run.py compare --episodes 3
python run.py dashboard --run-dir RUN_DIR
python run.py dashboard --run-dir RUN_DIR --save training_curves.png
python run.py train --resume RUN_DIR/checkpoints/latest.pt --epochs 10 --no-render
```

The comparison command with no checkpoints evaluates the three baseline controllers. You can pass checkpoints from different runs. All controllers use the first checkpoint's simulation configuration plus any explicit overrides for the comparison. Each evaluation or comparison writes a fresh directory with per-episode CSV, mean scores, and its settings. Comparison also writes a PNG chart.

### Window controls

| Mode | Keys |
| --- | --- |
| Pygame panel | Click the epoch field or **− / +**, then **Train**. **Enter** submits an edited count. **Esc** exits. |
| Simulator and playback | **Space** pauses or resumes. **R** restarts with the same scenario and seed. **N** cycles scenarios. **[ / ]** change the seed. **+ / −** change speed. **Esc** exits. |
| Playback | **C** cycles the selected checkpoint and other saved epoch files in its folder. Each change starts a fresh, greedy evaluation. |
| Live training | **Space** pauses or resumes. **R** ends the current episode early and starts the next scheduled one. **V** switches live drawing and pacing on or off. **D** toggles six training charts. **+ / −** change playback speed during training. **Esc** stops the worker. |
| Dashboard | Open an existing run and watch the charts refresh. **Esc** closes the window. |

The simulation window stays open after the last tick so you can inspect or replay the episode. Live training starts from the CLI. Its UI receives copied snapshots from a worker through a one-frame queue. The worker alone changes the model and simulator. A manually shortened episode is flagged in the training CSV. Stopping mid-epoch preserves earlier completed checkpoints. Headless training runs as fast as the CPU allows.

## Configuration, outputs, and resume

`configs/default.yaml`, `configs/simulation.yaml`, and `configs/training.yaml` hold the defaults. An optional `--config FILE` overlays the defaults. A top-level mapping such as `rates` or `training_mix` is replaced as a whole. Use `--set KEY=VALUE` for any setting. Named CLI flags take highest precedence. For example, run `python run.py simulate --min-green 7 --set queue_scale=20` or `python run.py train --training-scenario horizontal`. Use `python run.py MODE --help` to list direct flags.

Each training directory holds `config.json`, `run.json`, `training_metrics.csv`, `epoch_metrics.csv`, `evaluation_metrics.csv`, and its checkpoints. `loss_metrics.csv` appears after the first optimizer update. Use `--output-dir` or `--log-dir` to select the output root. Use `--checkpoint-dir` for a separate checkpoint root. Each run gets its own subdirectory. Checkpoints include both networks, Adam state, replay contents, random-generator states, training counters, exploration state, and effective configuration.

Resume starts a **new continuation directory** using the saved configuration. It copies available logs through the selected epoch and writes new metrics and checkpoints there. The source experiment stays accessible. `--epochs 10` means finish at epoch 10. With identical settings, an uninterrupted run and a resumed run use the same subsequent traffic and exploration sequences. `--checkpoint-interval` controls archival frequency. The final epoch is always saved. Full replay data can make long runs disk-intensive. Increase the interval to keep fewer checkpoints.

## Troubleshooting

- On a headless machine, use `simulate --no-render`, `train --no-render`, or `dashboard --save curves.png`.
- If a chart is empty, choose a training run with at least one completed episode.
- The browser panel overlays `configs/busy_live.yaml` before applying custom settings. Use the same arrival rates, demand, seed, and horizon when comparing it with standalone runs.
- The browser takes **additional** epochs. The terminal resume command takes the **final** epoch number.
