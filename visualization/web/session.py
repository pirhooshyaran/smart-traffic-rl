"""Local dashboard state. Playback, evaluation and learning never share a mutable model."""
import copy
import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from agent.policy import PolicyClock
from agent.q_network import build
from environment.network import Network
from evaluation.baselines import baseline_action, decode
from evaluation.evaluator import evaluate
from evaluation.actions import distribution
from training import checkpoint_manager as cp
from training import trainer
from utils.config_loader import load_config, scenario_names
from utils.logger import read_rows

EDIT = ("learning_rate", "episodes_per_epoch", "hidden_sizes", "gamma", "batch_size",
        "epsilon_start", "epsilon_end", "epsilon_decay_steps", "warmup_steps",
        "learn_every", "target_interval")
DEMAND = {"Light": .5, "Medium": .75, "Heavy": 1., "Rush": 1.25}


def initial(cfg):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg["seed"])
        return build(cfg).eval().requires_grad_(False)


def movie(cfg, policy, scenario, seed):
    """One deterministic inference rollout. The browser owns the shared playback clock."""
    net = Network(cfg, seed, scenario)
    clock = None if isinstance(policy, str) else PolicyClock(policy)
    frames = []
    while True:
        snap = net.snapshot()
        snap["queues"] = net.queues.tolist()
        frames.append(snap)
        if net.tick == cfg["max_steps"]:
            return frames
        action = baseline_action(policy, net) if isinstance(policy, str) else clock.step(net)
        net.advance(decode(action))


def episode_point(row):
    return dict(epoch=int(row["epoch"]), episode=int(row["episode"]),
                reward=float(row["episode_reward"]), epsilon=float(row["epsilon"]),
                loss=float(row["average_loss"]) if row["average_loss"] != "" else None)


def summarize(rows):
    return dict(actions=distribution(rows), stopped=mean(r["total_waiting_time"] / r["steps"] for r in rows),
                exited=mean(r["vehicles_exited"] for r in rows),
                wait=mean(r["average_waiting_time"] for r in rows),
                reward=-mean(r["total_waiting_time"] for r in rows),
                queue=mean(r["average_queue_length"] for r in rows))


def source_dir(path, data):
    return (path.parent / data.get("log_location", "..")).resolve()


def lineage(path, data):
    """Recover earlier epochs, including across successive Train clicks."""
    found, visited = {}, set()
    while path not in visited:
        visited.add(path)
        limit = int(data["epoch"])
        found.setdefault(limit, path)
        # A single downloaded file may sit beside unrelated experiments.
        manifest = source_dir(path, data) / "run.json"
        if not manifest.is_file():
            break
        for sibling in cp.sibling_checkpoints(path):
            n = int(sibling.stem.split("_")[-1])
            if 0 < n <= limit:
                found.setdefault(n, sibling)
        parent = json.loads(manifest.read_text(encoding="utf8")).get("resume")
        if not parent or not Path(parent).is_file():
            break
        path = Path(parent).resolve()
        data = cp.load(path)
    return dict(sorted(found.items()))


class Session:
    def __init__(self, cfg):
        torch.set_num_threads(1)
        self.defaults = cfg
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(1)
        self.evaluations = ThreadPoolExecutor(1)
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.closed = self.busy = False
        self.generation = self.revision = 0
        self.reset(cfg)

    def reset(self, cfg, path=None):
        paths, history = {}, []
        if path:
            path = Path(path).expanduser().resolve()
            data = cp.load(path)
            cfg = load_config(base=data["config"], overrides={
                "output_dir": self.defaults["output_dir"], "checkpoint_dir": self.defaults["checkpoint_dir"]})
            paths = lineage(path, data)
            history = [episode_point(r) for r in read_rows(source_dir(path, data) / "training_metrics.csv")
                       if int(r["epoch"]) <= data["epoch"]]
        models = {"fixed": "fixed", "queue": "queue", "0": initial(cfg)}
        for epoch, file in paths.items():
            models[str(epoch)] = cp.inference_model(cp.load(file)).requires_grad_(False)
        self.cfg, self.paths, self.history, self.models = cfg, paths, history, models
        self.epoch = max(paths, default=0)
        self.target = self.epoch
        self.error = self.progress = ""
        self.mix = cfg.get("panel_mix") or ("follow" if len(cfg["training_mix"]) == 1 else "configured")
        self.base_rates = cfg.get("panel_base_rates") or cfg["rates"]
        self.apply(cfg.get("panel_scenario") or next(iter(cfg["training_mix"])), cfg.get("panel_demand") or "Heavy",
                   cfg["eval_seed"])
        self.revision += 1

    def apply(self, scenario, demand, seed):
        if scenario not in scenario_names(self.cfg) or demand not in DEMAND:
            raise ValueError("Choose a listed scenario and demand.")
        rates = {k: [x * DEMAND[demand] for x in v] for k, v in self.base_rates.items()}
        self.cfg = load_config(base=self.cfg, overrides=dict(rates=rates, eval_seed=seed,
            panel_base_rates=self.base_rates, panel_scenario=scenario, panel_demand=demand))
        self.scenario, self.demand = scenario, demand
        self.generation += 1
        self.scores, self.raw = {}, {}
        self.eval_error = ""
        self.schedule(list(self.models))

    def schedule(self, keys):
        generation, cfg, scenario = self.generation, self.cfg, self.scenario
        def check():
            if self.closed or generation != self.generation:
                raise trainer.StopTraining()
        def work():
            try:
                for key, model in models:
                    check()
                    rows = evaluate(cfg, model, [scenario], cfg["eval_episodes"], cfg["eval_seed"],
                                    key, int(key) if key.isdigit() else 0, stop=check)
                    with self.lock:
                        check()
                        self.raw[key] = rows
                        self.scores[key] = summarize(rows)
            except trainer.StopTraining:
                pass
            except Exception as exc:
                traceback.print_exc()
                with self.lock:
                    if generation == self.generation:
                        self.eval_error = str(exc)
        models = [(k, self.models[k]) for k in keys]
        self.evaluations.submit(work)

    def state(self):
        with self.lock:
            return dict(cfg=self.cfg, epoch=self.epoch, target=self.target, busy=self.busy,
                        paused=self.pause.is_set(), stopping=self.busy and self.stop.is_set(),
                        progress=self.progress, error=self.error or self.eval_error,
                        history=list(self.history), scores=dict(self.scores), models=list(self.models),
                        path=str(self.paths.get(self.epoch, "")), mix=self.mix, revision=self.revision,
                        generation=self.generation)

    def films(self, left, generation, epoch):
        with self.lock:
            if generation != self.generation or epoch != self.epoch:
                return None
            right = str(epoch) if epoch else "fixed"
            args = self.cfg, self.scenario, self.cfg["eval_seed"]
            policies = self.models[left], self.models[right]
        a = movie(args[0], policies[0], *args[1:])
        b = movie(args[0], policies[1], *args[1:]) if left != right else a
        return dict(left=a, right=b)

    def files(self):
        root = Path(self.defaults["checkpoint_dir"] or self.defaults["output_dir"])
        return sorted((str(p.resolve()) for p in root.glob("train_*/checkpoints/dqn_epoch_*.pt")), reverse=True)

    def command(self, op, values):
        with self.lock:
            if self.busy:
                if op == "pause":
                    self.pause.set()
                elif op == "resume":
                    self.pause.clear()
                elif op == "stop":
                    self.stop.set()
                    self.pause.clear()
                else:
                    raise ValueError("Finish or stop the active batch first.")
            elif op == "train":
                self.start(values)
            elif op == "apply":
                self.apply(values["scenario"], values["demand"], values["seed"])
            elif op == "compare":
                self.apply(self.scenario, self.demand, self.cfg["eval_seed"])
            elif op == "new":
                self.reset(self.defaults)
            elif op == "load":
                if not values.get("path"):
                    raise ValueError("Select a trusted project checkpoint.")
                self.reset(self.defaults, values["path"])
            else:
                raise ValueError("This action is unavailable.")
            return self.state()

    def start(self, values):
        count = values["count"]
        if type(count) is not int or count < 1:
            raise ValueError("Enter a positive whole number of additional epochs.")
        changes = {k: values[k] for k in EDIT if k in values}
        mix = values.get("mix", self.mix)
        changes.update(epochs=self.epoch + count, checkpoint_interval=1, panel_mix=mix,
                       training_mix=self.defaults["training_mix"] if mix == "configured" else {self.scenario: 1.})
        cfg = load_config(base=self.cfg, overrides=changes)
        if cfg["hidden_sizes"] != self.cfg["hidden_sizes"]:
            if self.paths:
                raise ValueError("Use New run before changing the architecture.")
            self.models["0"] = initial(cfg)
            self.apply(self.scenario, self.demand, cfg["eval_seed"])
        self.cfg, self.mix = cfg, mix
        self.target = cfg["epochs"]
        self.error = ""
        self.progress = "Preparing training"
        self.stop.clear()
        self.pause.clear()
        self.busy = True
        self.pool.submit(self.train, cfg, self.paths.get(self.epoch))

    def train(self, cfg, resume):
        try:
            trainer.run_training(cfg, resume=resume, live=self, observer=self)
        except Exception as exc:
            traceback.print_exc()
            with self.lock:
                self.error = str(exc)
        finally:
            with self.lock:
                self.history = [p for p in self.history if p["epoch"] <= self.epoch]
                self.progress = "Stopped at the last complete epoch" if self.stop.is_set() else ""
                self.pause.clear()
                self.busy = False

    def before_tick(self):
        while self.pause.is_set() and not self.stop.wait(.05):
            pass
        if self.stop.is_set():
            raise trainer.StopTraining()
        return False

    def poll_evaluation(self):
        self.progress = "Evaluating epoch %d of %d" % (self.epoch + 1, self.target)
        self.before_tick()

    def publish(self, net, status):
        self.progress = ("Epoch %d / %d   ·   Episode %d   ·   Tick %d / %d   ·   Reward %g" %
                         (status["epoch"], self.target, status["episode"], net.tick,
                          self.cfg["max_steps"], status["reward"]))

    def episode_done(self, row):
        with self.lock:
            self.history.append(episode_point(row))

    def saved(self, epoch, path, network, rows):
        with self.lock:
            key = str(epoch)
            self.models[key] = copy.deepcopy(network).eval().requires_grad_(False)
            self.paths[epoch] = path
            self.epoch = epoch
            selected = [dict(r, controller=key) for r in rows if r["scenario"] == self.scenario]
            self.raw[key] = selected
            self.scores[key] = summarize(selected)

    def close(self):
        self.closed = True
        self.stop.set()
        self.pause.clear()
        self.pool.shutdown(wait=True)
        self.evaluations.shutdown(wait=True)
