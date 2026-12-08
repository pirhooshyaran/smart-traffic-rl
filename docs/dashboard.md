# Using the dashboard

[Project home](../README.md) · [Algorithm and metrics](method.md) · [Command line](cli.md)

Run `python run.py panel` from the repository root. The browser connects to a local Python process. If the tab does not open, copy the URL printed in your terminal. Use **Exit** or Ctrl+C to stop the server. Closing the tab leaves it running.

The default experiment uses balanced arrivals, Medium demand, five evaluation seeds (100–104), and 350 ticks per episode. The shared network has two hidden layers of 64 units each.

## Your first experiment

1. Watch both maps. At zero epochs both use fixed-time signals, so their numbers match. Training starts only when you click **Train**. The app also evaluates the queue rule and the seeded, untrained DQN for reference. These evaluations never update weights.
2. Keep **Fixed time** on the left for the fixed schedule. To isolate the effect of learning on the neural network, choose **Untrained DQN** instead. It uses the same seed and architecture as the starting network. The right map follows the most recently completed epoch automatically.
3. Enter **1** additional epoch and click **Train**. By default, each epoch contains eight episodes of 350 ticks. The progress line shows the active training episode. Reward, loss and exploration curves update after each episode. Loss appears after optimizer updates begin.
4. After the epoch is evaluated and saved, both maps show their respective controllers at the same simulation tick. Choose **2** more epochs and train again to reach epoch 3. The app restores the weights, target network, Adam state, replay buffer, random generators and exploration progress.
5. Compare the latest controller with an earlier epoch by choosing it on the left or clicking **Replay** in the table. The right stays on the latest completed policy. **Expand** enlarges either map. Press Esc to leave full screen.
6. **Pause**, **Step**, the time slider, **Replay both** and speed affect playback only. **Pause training**, **Resume training** and **Stop training** control learning separately. Stop discards the unfinished epoch. A checkpoint already being written may finish first.

## Interpreting improvements

- The maps are synchronized, looping, inference-only rollouts. They start a few ticks into the episode so cars are visible. Replay starts at tick zero. When the latest model changes, its whole trajectory is recomputed from the same initial conditions. The displayed time is preserved. The maps never show exploratory training actions.
- Each live change compares the **same metric** between maps at the same tick. Fewer stopped cars and lower mean waiting time are better. More exits and higher reward are better. Changes from zero and changes in reward use absolute units. A red result is possible after training.
- Road edges show the number stopped on each incoming approach. Green means 0–2, amber 3–5 and red 6 or more. The main stopped count includes the entry backlog. Each map also shows vehicles physically stopped on the road. This prevents a blocked entrance from looking artificially good. Expand **Live traffic history** for both time series.
- **Performance by epoch** uses full episodes across five matched evaluation seeds by default. The dashed line is fixed time. Each chart also reports change from the previous available evaluated epoch. The table identifies the DQN with the lowest mean wait. Use multiple seeds to judge improvement. A single live snapshot can be misleading.
- **Select models** filters the table. **Run comparison** recomputes all available controllers. **Export CSV** downloads each controller and seed once evaluation finishes. Controller IDs are fixed, queue, 0 for the initial DQN, and positive epoch numbers. The file includes demand, scenario, counts, waiting times and reward.

## Reading the action frequencies

The selector follows the latest completed epoch or lets you inspect another controller. Before training, the chart shows the untrained network while both maps default to fixed time. The chart pools complete evaluation runs without random exploration. Each intersection shows three separate quantities.

1. How often the controller requested Hold or Switch relative to the current green. During clearance the reference is the upcoming green.
2. How often the requested direction was north–south or east–west.
3. How much time each direction actually received green. Gray covers yellow and all-red time.

The first two rows count decisions. The third counts simulation ticks. Fixed time, the queue rule and the joint DQN make requests every tick. The shared Double DQN makes 70 requests per light in a 350-tick run. A repeated Switch request can alternate directions. A constant north–south request can still produce east–west green because maximum green is enforced.

A warning flags a single combined request at least 95% of the time, or a local Hold/Switch choice at least 95% of the time at any junction. This is a diagnostic heuristic. Check waiting time and throughput before interpreting it. Expand the histogram for the 16 combinations of four binary requests. The shared network itself has two outputs.

CSV exports include decision counts, counts for combined patterns 00–15, Hold counts by light, and actual green ticks by axis. Re-evaluate saved controllers to collect any missing action statistics.

## Traffic and training settings

Choose scenario, demand and starting evaluation seed, then click **Apply**. This recomputes comparisons under the new conditions without training. The displayed seed is also the first evaluation seed. Choose a fresh range for a final check if you have selected models using the default seeds.

Heavy uses the bundled busy rates. Light, Medium and Rush multiply the configured rates by 0.5, 0.75 and 1.25. The default training scenario follows the applied scenario. Advanced settings can instead use the launch configuration's training mix. Training draws separate seeds. Changing demand affects subsequent training and all displayed evaluations. Historical training curves retain their original conditions.

The default hidden widths are `64,64`. Enter one to four comma-separated widths before starting. After the first completed epoch, choose **New run** to change architecture. You can adjust learning rate, episodes per epoch and advanced settings between batches. Changing exploration settings recalculates epsilon at the existing global step.

## Saving and continuing

Every completed epoch is saved automatically. Each Train click creates a continuation directory under `outputs` by default. It copies earlier metric history and links back to the previous batch through `run.json`. The newest checkpoint path appears below the comparison table. Keep the run directories together. Full replay buffers can use significant disk space.

**Save checkpoint** downloads an extra copy of the current completed checkpoint. **Load checkpoint** lists local runs and accepts an absolute path to a trusted project checkpoint. A standalone checkpoint can resume learning. Earlier curves and selectable epochs require the original logs and checkpoint folders to remain accessible. **New run** clears the dashboard and restores launch settings, leaving saved files on disk. Restarting the application also begins at zero until you explicitly load a checkpoint.
