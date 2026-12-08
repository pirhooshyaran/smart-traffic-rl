"""A single training worker accepts additive requests and idles between them."""
import copy
import queue
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from evaluation.evaluator import evaluate
from training.trainer import StopTraining, run_training
from utils.logger import append_rows
from visualization.live import LiveControl


class PanelSession(LiveControl):
    def __init__(self, cfg):
        super().__init__(cfg["simulation_speed"])
        self.cfg = cfg
        self.requests = queue.Queue()
        self.events = queue.Queue()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = self.pool.submit(self.work)

    def work(self):
        try:
            # A fixed-time comparison uses no learning or model initialization.
            self.reference = evaluate(self.cfg, "fixed", ["balanced"], self.cfg["eval_episodes"],
                                      self.cfg["eval_seed"], "Fixed time", stop=self.check_stop)
            self.events.put(("reference", mean(r["average_waiting_time"] for r in self.reference)))
            self.first_batch = self.requests.get()
            if self.first_batch is not None and not self.stop.is_set():
                return run_training(self.cfg, live=self, batches=self)
        except StopTraining:
            return None

    def request(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("Enter a positive whole number of epochs.")
        self.requests.put(count)

    def epochs(self, completed):
        """The generator suspends between batches; the agent and optimizer stay alive."""
        append_rows(self.run_dir / "panel_fixed_time.csv", self.reference)
        count = self.first_batch
        while count is not None and not self.stop.is_set():
            target = completed + count
            for epoch in range(completed + 1, target + 1):
                yield epoch, target
            completed = target
            count = self.requests.get()

    def episode_done(self, row):
        self.events.put(("episode", (row["episode"], row["episode_reward"])))

    def epoch_done(self, epoch, target, rows, network):
        wait = mean(r["average_waiting_time"] for r in rows if r["scenario"] == "balanced")
        self.events.put(("epoch", (epoch, wait)))
        if epoch == target:
            # Transfer a separate inference-only model. The UI never touches training weights.
            model = copy.deepcopy(network).requires_grad_(False).eval()
            self.events.put(("preview", (epoch, model)))

    def close(self):
        self.stop.set()
        self.requests.put(None)
        self.pool.shutdown(wait=True)
