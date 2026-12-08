"""Training curves and paired evaluation summaries use separate figures and CSVs."""
import numpy as np

from evaluation.evaluator import SCORES
from utils.logger import read_rows


class Dashboard:
    def __init__(self, run, window, compact=False):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        self.run, self.window = run, window
        self.figure = Figure(figsize=(6.5, 6.65) if compact else (11, 6.5), dpi=100)
        self.canvas = FigureCanvasAgg(self.figure)
        self.axes = self.figure.subplots(3, 2) if compact else self.figure.subplots(2, 3)
        self.figure.suptitle("Training history")

    def refresh(self):
        episodes = read_rows(self.run / "training_metrics.csv")
        losses = read_rows(self.run / "loss_metrics.csv")
        metrics = (("episode_reward", "Reward"), ("average_waiting_time", "Wait / vehicle"),
                   ("average_queue_length", "Queue / approach"), ("vehicles_exited", "Vehicles exited"),
                   ("loss", "DQN loss"), ("epsilon", "Exploration probability"))
        for ax, (key, title) in zip(self.axes.flat, metrics):
            ax.clear()
            update = key == "loss"
            rows = losses if update else episodes
            x = [int(row["global_step" if update else "episode"]) for row in rows]
            y = [float(row[key]) for row in rows]
            ax.plot(x, y, color="#92b6d5", lw=1)
            if len(y) >= self.window:
                smoothed = np.convolve(y, np.ones(self.window) / self.window, mode="valid")
                ax.plot(x[self.window - 1:], smoothed, color="#155078", lw=1.8)
            ax.set_title(title)
            ax.set_xlabel("Training step" if update else "Episode")
            ax.grid(alpha=.2)
        self.figure.tight_layout(rect=(0, 0, 1, .96), pad=1.3)
        self.canvas.draw()

    def surface(self):
        import pygame
        return pygame.image.frombuffer(self.canvas.buffer_rgba(), self.canvas.get_width_height(), "RGBA").copy()


def show_dashboard(run, window, output=None):
    dash = Dashboard(run, window)
    dash.refresh()
    if output:
        dash.figure.savefig(str(output), dpi=130)
        return
    import pygame
    import time
    pygame.display.init()
    try:
        screen = pygame.display.set_mode(dash.canvas.get_width_height())
        pygame.display.set_caption("Training history | " + run.name)
        clock = pygame.time.Clock()
        next_refresh = 0.
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
            if time.monotonic() >= next_refresh:
                dash.refresh()
                screen.blit(dash.surface(), (0, 0))
                pygame.display.flip()
                next_refresh = time.monotonic() + 2
            clock.tick(20)
    finally:
        pygame.display.quit()


def save_comparison(rows, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(12, 7))
    FigureCanvasAgg(figure)
    labels = [r["controller"] for r in rows]
    for ax, key in zip(figure.subplots(2, 3).flat, SCORES):
        ax.bar(range(len(labels)), [r[key] for r in rows], color="#36769a")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_title(key.replace("_", " ").capitalize())
    figure.tight_layout(pad=2)
    figure.savefig(str(path), dpi=130)
