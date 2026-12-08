# Traffic model and learning algorithm

[Project home](../README.md) · [Dashboard](dashboard.md) · [Command line](cli.md)

## How the simulator and agent work

- **Traffic.** Eight straight routes enter from the boundaries. Each visits two intersections and exits via a third road segment. Each direction has one lane. Vehicles advance up to one cell per tick, queue behind the vehicle ahead, and cross a stop line only on their green. Demand waiting for room at an entry remains in a first-in, first-out backlog and accumulates waiting time. The standalone simulator and baselines can run without importing PyTorch.
- **Demand.** Each entry uses its own seeded Poisson generator. The four standard scenarios are balanced, horizontal-heavy, vertical-heavy, and dynamic. Dynamic demand uses these profiles for the first 30%, next 40%, and final 30% of an episode. Training scenario choices, exploration, and traffic draws use separate random generators.
- **Signals.** The four least significant bits of the action encode intersections I1–I4, with I1 at bit 0. Within each bit, 0 requests north–south green and 1 requests east–west green. Action 5 therefore requests east–west at I1 and I3. The environment enforces green durations of 5–30 ticks, followed by two yellow ticks and one all-red tick before the other direction turns green. Requests during clearance are ignored. The maximum green forces a switch.
- **Shared control.** By default, all four intersections use the same 12 → 64 → 64 → 2 network. At each decision, it scores Hold and Switch independently for each light. Exploration is sampled independently per light. The selected requests are converted once to absolute directions and held for five simulation ticks. The simulator continues enforcing minimum and maximum green, yellow and all-red rules on every tick.
- **Local observation.** The first four features describe the current or already committed green axis. The next four describe the opposing axis. For each axis the features are total stopped, larger of the two approach queues, mean accumulated approach wait among stopped cars and occupancy of the final five cells on both approaches. Queue and wait values use x/(x+scale) so large backlogs remain distinguishable. The last four features indicate green, yellow, all-red and elapsed fraction. The optional joint DQN uses the full 56-value Gymnasium observation and selects one of 16 combined actions every tick.
- **Learning reward.** For each intersection and tick, the cost is its stopped count including entry backlog. Divide its negative by 4 × queue_scale × 5. Sum these local rewards over the decision window with per-tick discount gamma. A fixed divisor preserves the cost of a long queue. The displayed episode reward is the negative of total network waiting time in vehicle-ticks.
- **Double DQN.** Store four transitions per decision, including the actual window duration d. The online network selects the next action and the target network estimates its value. The bootstrap multiplier is gamma raised to d. Terminal transitions omit the bootstrap. A time-limit truncation represents continuing traffic, so it retains the bootstrap even for a short final window.
- **Defaults.** Adam with learning rate 0.0005, Huber loss, batch size 64 and a 50,000-transition replay buffer. After 128 warm-up ticks, update once per joint decision by default. The target synchronizes every 200 updates. Exploration decays from 1.0 to 0.05 over 60,000 simulation ticks. The dashboard's training reward includes exploration. Model evaluation is greedy.
- **Baselines.** Fixed time requests a switch after 15 green ticks. The queue rule chooses the axis with more stopped vehicles at each intersection and keeps the current direction on a tie. Random chooses a joint action uniformly. All three obey the same signal and vehicle rules as DQN.

## Metrics and fair comparisons

Training traffic seeds are drawn from the upper half of the unsigned 32-bit range. Evaluation seeds occupy the lower half, starting at 100 by default. Each controller gets the same scenario, seed, and episode length. The random controller's action generator is independent of arrivals. `--episodes` on an evaluation command means **episodes per scenario**. For example, 5 episodes across all four scenarios produce 20 rows per controller.

| Metric | Definition |
| --- | --- |
| Total waiting time | All stopped vehicle-ticks accumulated so far, including vehicles still queued at the horizon. |
| Average waiting time | Total waiting time divided by the number of generated vehicles, including those still waiting or traveling. |
| Average queue length | Total waiting time divided by elapsed ticks and 16 incoming approaches. Entry backlog counts toward its first approach. |
| Maximum queue length | Largest stopped count on any single approach at any tick in the episode. |
| Vehicles exited | Vehicles that completed the full route and left the network. |
| Phase changes | Intersections that started a green-to-yellow transition, summed over the episode. |

Summary CSVs and comparison charts report the arithmetic mean of per-episode metrics. The raw CSV retains each scenario and seed. Inspect waiting time, throughput, and vehicles remaining at the horizon together. The standalone plotting window shows reward, waiting time, queue length, exits, loss, and epsilon. Curves use the raw values plus a configurable moving average. A blank loss panel means no optimizer updates have been logged yet.
