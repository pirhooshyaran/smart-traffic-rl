"""Worker snapshots go through a bounded queue; UI commands use thread-safe events."""
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from training.trainer import StopTraining, run_training
from visualization.pygame_renderer import Viewer, change_speed


class LiveControl:
    def __init__(self, speed):
        self.frames = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.reset = threading.Event()
        self.render = threading.Event()
        self.render.set()
        self.speed = speed
        self.run_dir = None
        self.last_summary = 0.
        self.evaluating = threading.Event()

    def check_stop(self):
        if self.stop.is_set():
            raise StopTraining()

    def poll_evaluation(self):
        self.evaluating.set()
        self.check_stop()
        while self.pause.is_set():
            if self.stop.wait(.03):
                raise StopTraining()

    def before_tick(self):
        self.evaluating.clear()
        self.check_stop()
        while self.pause.is_set() and not self.reset.is_set():
            if self.stop.wait(.03):
                raise StopTraining()
        if self.reset.is_set():
            self.reset.clear()
            return True
        return False

    def publish(self, net, status):
        drawing = self.render.is_set()
        now = time.monotonic()
        if not drawing and now - self.last_summary < .25:
            return
        frame = net.snapshot() if drawing else {
            "metrics": net.metrics(), "scenario": net.generator.scenario,
            "cars": (), "signals": tuple(light.state for light in net.lights),
            "length": net.cfg["cells_per_segment"]}
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait((frame, status, now))
        self.last_summary = now
        if drawing and self.stop.wait(1.0 / (8 * self.speed)):
            raise StopTraining()


def live_training(cfg, resume):
    from visualization.dashboard import Dashboard
    viewer = Viewer(cfg, "Live training")
    control = LiveControl(cfg["simulation_speed"])
    last = previous = None
    status = {}
    stamp = 0.
    dash = chart = None
    next_plot = 0.
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(run_training, cfg, resume, control)
            try:
                while not task.done():
                    for key in viewer.pump():
                        if key == "quit":
                            control.stop.set()
                        elif key == "space":
                            if control.pause.is_set():
                                control.pause.clear()
                            else:
                                control.pause.set()
                        elif key == "r" and not control.evaluating.is_set():
                            control.reset.set()
                        elif key in ("+", "-"):
                            control.speed = change_speed(control.speed, key)
                        elif key == "v":
                            if control.render.is_set():
                                control.render.clear()
                            else:
                                control.render.set()
                        elif key == "d" and control.run_dir:
                            if dash:
                                dash = chart = None
                            else:
                                dash = Dashboard(control.run_dir, cfg["moving_average"], compact=True)
                                next_plot = 0.
                    try:
                        frame, status, current = control.frames.get_nowait()
                        previous = last if last and frame["metrics"]["steps"] > last["metrics"]["steps"] else None
                        last, stamp = frame, current
                    except queue.Empty:
                        pass
                    now = time.monotonic()
                    if dash and now >= next_plot:
                        dash.refresh()
                        chart = dash.surface()
                        next_plot = now + 2
                    message = dict(status, speed="%gx" % control.speed)
                    message["status"] = ("Paused" if control.pause.is_set() else
                                         ("Evaluating" if control.evaluating.is_set() else "Training"))
                    viewer.draw(last, message, ["Space  Pause / resume     Esc  Stop", "R  End episode and reset",
                                                "+ / -  Speed     V  Toggle drawing", "D  Open / close charts"],
                                previous, min(1., (now - stamp) * 8 * control.speed), control.render.is_set(), chart)
                    viewer.clock.tick(viewer.fps)
            finally:
                control.stop.set()
            return task.result()
    finally:
        viewer.close()
