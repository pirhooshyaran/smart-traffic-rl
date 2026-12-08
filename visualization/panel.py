"""Single-window traffic preview, click-to-train batches, and matched evaluation."""
import queue
import time
from collections import deque

import pygame

from agent.policy import PolicyClock
from environment.traffic_env import TrafficNetworkEnv
from evaluation.baselines import baseline_action
from training.panel_session import PanelSession
from visualization.pygame_renderer import draw_network

SIZE = (1136, 704)
BG = (16, 25, 34)
CARD = (25, 38, 50)
EDGE = (56, 75, 88)
TEXT = (237, 242, 241)
MUTED = (163, 184, 193)
MINT = (110, 226, 187)
GOLD = (248, 190, 104)
BLUE = (122, 186, 246)


class TrafficPanel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.completed = self.target = 0
        self.preview_model = None
        self.busy = self.has_training_frame = False
        self.error = ""
        self.epoch_input = "1"
        self.editing = self.select_all = False
        self.rewards = []
        self.waits = []
        self.stops = deque(maxlen=100)
        self.fixed_wait = None
        self.progress = {}
        self.prev_frame = None
        self.preview = TrafficNetworkEnv(cfg)
        self.last_tick = time.monotonic()
        self.preview_interval = 1.0 / 10
        self.reset_preview(prefill=True)
        self.worker = PanelSession(cfg)

    def reset_preview(self, prefill=False):
        self.obs, _ = self.preview.reset(seed=self.cfg["eval_seed"], options={"scenario": "balanced"})
        self.clock = PolicyClock(self.preview_model) if self.preview_model is not None else None
        self.progress = {}
        self.stops.clear()
        self.prev_frame = None
        self.frame = self.preview.network.snapshot()
        if prefill:
            for _ in range(min(18, self.cfg["max_steps"] - 1)):
                self.preview_step()
        self.last_tick = time.monotonic()

    def preview_step(self):
        if self.preview.network.tick >= self.cfg["max_steps"]:
            self.reset_preview()
        if self.preview_model is None:
            action = baseline_action("fixed", self.preview.network)
        else:
            action = self.clock.step(self.preview.network)
        self.obs, _, _, _, info = self.preview.step(action)
        self.prev_frame, self.frame = self.frame, self.preview.network.snapshot()
        self.stops.append((info["steps"], info["stopped"]))

    def submit(self):
        if self.busy or self.error:
            return
        count = int(self.epoch_input or "0")
        if count < 1:
            self.editing = self.select_all = True
            return
        self.editing = self.select_all = False
        self.has_training_frame = False
        self.busy = True
        self.target = self.completed + count
        self.batch_start = self.completed
        self.worker.request(count)

    def update(self, now):
        try:
            frame, info, stamp = self.worker.frames.get_nowait()
            if self.busy and info["epoch"] > self.batch_start:
                sequential = self.progress.get("episode") == info["episode"] and self.has_training_frame
                self.prev_frame = self.frame if sequential else None
                if not sequential:
                    self.stops.clear()
                self.frame, self.progress, self.last_tick = frame, info, stamp
                self.has_training_frame = True
                m = frame["metrics"]
                self.stops.append((m["steps"], m["stopped"]))
        except queue.Empty:
            pass
        while True:
            try:
                kind, value = self.worker.events.get_nowait()
            except queue.Empty:
                break
            if kind == "reference":
                self.fixed_wait = value
            elif kind == "episode":
                self.rewards.append(value)
            elif kind == "epoch":
                self.completed = value[0]
                self.waits.append(value)
            elif kind == "preview":
                self.completed, self.preview_model = value
                self.busy = self.has_training_frame = False
                self.reset_preview(prefill=True)
        if self.worker.job.done() and not self.error:
            problem = self.worker.job.exception()
            if problem is not None:
                self.error = str(problem) or type(problem).__name__
                print("Panel training error:", repr(problem), flush=True)
                self.busy = self.has_training_frame = False
                self.reset_preview(prefill=True)
        if not self.busy:
            elapsed = max(0, now - self.last_tick)
            ticks = min(int(elapsed / self.preview_interval), 4)
            for _ in range(ticks):
                self.preview_step()
            if ticks:
                self.last_tick = now - elapsed % self.preview_interval

    def state_label(self):
        if self.error:
            return "Training interrupted"
        if not self.busy:
            return "Trained DQN preview" if self.preview_model is not None else "Fixed-time preview"
        if not self.has_training_frame:
            return "Starting training"
        if self.worker.evaluating.is_set():
            return "Evaluating DQN"
        return "Training DQN"

    def close(self):
        self.worker.close()
        self.preview.close()


class PanelWindow:
    minus = pygame.Rect(566, 117, 43, 40)
    field = pygame.Rect(615, 117, 95, 40)
    plus = pygame.Rect(716, 117, 43, 40)
    train = pygame.Rect(774, 117, 329, 40)

    def __init__(self):
        pygame.display.init()
        pygame.font.init()
        desktop = pygame.display.get_desktop_sizes()[0]
        scale = min(1., (desktop[0] - 32) / SIZE[0], (desktop[1] - 72) / SIZE[1])
        self.screen = pygame.display.set_mode(tuple(max(1, int(v * scale)) for v in SIZE), pygame.RESIZABLE)
        pygame.display.set_caption("Traffic signal control")
        self.canvas = pygame.Surface(SIZE)
        self.map = pygame.Surface((650, 665))
        self.fonts = {}
        self.clock = pygame.time.Clock()

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = pygame.font.SysFont("segoeui,dejavusans", size, bold=bold)
        return self.fonts[key]

    def text(self, x, y, message, size=14, color=TEXT, bold=False, right=False):
        img = self.font(size, bold).render(str(message), True, color)
        self.canvas.blit(img, (x - img.get_width() if right else x, y))
        return img.get_width()

    def card(self, rect):
        pygame.draw.rect(self.canvas, CARD, rect, border_radius=12)

    def button(self, rect, label, enabled=True, primary=False, focus=False):
        fill = MINT if primary and enabled else (36, 51, 64)
        pygame.draw.rect(self.canvas, fill, rect, border_radius=6)
        if not primary or not enabled:
            pygame.draw.rect(self.canvas, MINT if focus else EDGE, rect, 1, border_radius=6)
        color = BG if primary and enabled else (TEXT if enabled else MUTED)
        img = self.font(16, primary).render(label, True, color)
        self.canvas.blit(img, img.get_rect(center=rect.center))

    def plot(self, rect, title, points, color, xname, empty, reference=None, decimals=0):
        self.card(rect)
        x, y, w, h = rect
        self.text(x + 16, y + 10, title, 16, bold=True)
        if points:
            val = points[-1][1]
            self.text(x + w - 16, y + 10, f"{val:,.{decimals}f}", 17, color, True, True)
        offset = 61 if reference is not None else 44
        left, top, width, height = x + 66, y + offset, w - 86, h - offset - 29
        values = [p[1] for p in points]
        if reference is not None:
            values.append(reference)
        if not values:
            self.text(x + 16, y + 54, empty, 13, MUTED)
            return
        ymin, ymax = min(0, min(values)), max(0, max(values))
        if ymax == ymin:
            ymax = ymin + 1
        xmin = points[0][0] if points else 1
        xmax = max(xmin + 1, points[-1][0] if points else 2)

        def pos(i, v):
            return (round(left + (i - xmin) * width / (xmax - xmin)),
                    round(top + (ymax - v) * height / (ymax - ymin)))

        for v in (ymax, ymin):
            yy = pos(xmin, v)[1]
            pygame.draw.line(self.canvas, EDGE, (left, yy), (left + width, yy))
            self.text(left - 7, yy - 8, f"{v:,.{decimals}f}", 11, MUTED, right=True)
        if reference is not None:
            yy = pos(xmin, reference)[1]
            for xx in range(left, left + width, 11):
                pygame.draw.line(self.canvas, GOLD, (xx, yy), (min(left + width, xx + 6), yy), 2)
        if points:
            # At most two extrema per screen column, in chronological order.
            series = points
            if len(points) > 2 * width:
                stride = (len(points) + width - 1) // width
                series = [points[0]]
                for start in range(0, len(points), stride):
                    chunk = points[start:start + stride]
                    lo = min(chunk, key=lambda p: p[1])
                    hi = max(chunk, key=lambda p: p[1])
                    series.extend(sorted({lo, hi}))
                series.append(points[-1])
            coords = [pos(i, v) for i, v in series]
            if len(coords) > 1:
                pygame.draw.lines(self.canvas, color, False, coords, 2)
            pygame.draw.circle(self.canvas, color, coords[-1], 3)
        self.text(left, y + h - 23, f"{xname} {xmin}", 11, MUTED)
        if len(points) > 1:
            self.text(left + width, y + h - 23, str(points[-1][0]), 11, MUTED, right=True)

    def draw(self, p):
        self.canvas.fill(BG)
        self.text(24, 16, "Traffic signal control", 27, bold=True)
        label = p.state_label()
        self.text(1112, 24, label, 16, GOLD if p.busy else MINT, True, True)
        self.card((20, 70, 516, 465))
        self.text(36, 82, "Live traffic", 19, bold=True)
        if p.busy and p.has_training_frame:
            desc = f"{p.frame['scenario'].capitalize()}  /  Episode {p.progress['episode']}"
        else:
            desc = f"Balanced  /  Preview seed {p.cfg['eval_seed']}"
        self.text(520, 85, desc, 13, MUTED, right=True)
        self.map.fill((21, 42, 45))
        interval = 1 / (8 * p.worker.speed) if p.busy else p.preview_interval
        frac = min(1., max(0., (time.monotonic() - p.last_tick) / interval))
        draw_network(self.map, p.frame, self.font(21, True), p.prev_frame, frac)
        # Keep roads square on both wide and small screens.
        self.canvas.blit(pygame.transform.smoothscale(self.map, (404, 413)), (76, 115))

        self.card((20, 548, 516, 136))
        self.text(36, 558, "Current episode", 16, bold=True)
        m = p.frame["metrics"]
        self.text(520, 561, f"Tick {m['steps']} / {p.cfg['max_steps']}", 12, MUTED, right=True)
        for i, (name, val) in enumerate((("Cars exited", m["vehicles_exited"]), ("Stopped now", m["stopped"]),
                                         ("On road", m["in_network"]), ("Reward so far", -m["total_waiting_time"]))):
            x = 36 + i * 124
            self.text(x, 592, name, 13, MUTED)
            self.text(x, 611, f"{val:,}", 20, TEXT, True)
        self.text(36, 650, f"Mean wait  {m['average_waiting_time']:.1f} ticks / car", 13, BLUE)
        self.text(520, 650, f"At entry  {m['pending']}", 13, MUTED, right=True)

        self.card((549, 70, 567, 134))
        self.text(566, 82, "Epochs to train", 17, bold=True)
        enabled = not p.busy and not p.error
        self.text(1102, 86, f"{p.completed} {'epoch' if p.completed == 1 else 'epochs'} completed", 13, MUTED, right=True)
        self.button(self.minus, "−", enabled)
        field_label = p.epoch_input if len(p.epoch_input) <= 7 else "…" + p.epoch_input[-6:]
        self.button(self.field, field_label, enabled, focus=p.editing)
        self.button(self.plus, "+", enabled)
        self.button(self.train, "Training…" if p.busy else "Train", enabled and bool(int(p.epoch_input or "0")), primary=True)
        if p.error:
            detail = (p.error[:69] + "…") if len(p.error) > 70 else p.error
        elif p.busy:
            epoch = p.progress.get("epoch", p.batch_start + 1)
            detail = f"Epoch {epoch} of {p.target}    ·    {label}"
            if p.has_training_frame:
                detail += f"    ·    Exploration {p.progress['epsilon']:.2f}"
        elif p.completed:
            detail = f"Showing epoch {p.completed}. Choose more epochs to continue."
        else:
            detail = "Fixed-time signals are running. Click Train to start learning."
        self.text(566, 171, detail, 13, GOLD if p.error else MUTED)

        self.plot(pygame.Rect(549, 217, 567, 131), "Stopped cars", list(p.stops), MINT,
                  "Tick", "Waiting for traffic")
        self.plot(pygame.Rect(549, 359, 567, 140), "Training reward per episode", p.rewards, BLUE,
                  "Episode", "The first point appears after one training episode.")
        self.plot(pygame.Rect(549, 510, 567, 174), "Evaluation wait · ticks per car", p.waits, MINT,
                  "Epoch", "Measuring fixed-time traffic…", p.fixed_wait, 1)
        if p.fixed_wait is not None:
            note = f"Fixed time  {p.fixed_wait:.1f}"
            if p.waits:
                delta = p.waits[-1][1] - p.fixed_wait
                if abs(delta) < .05:
                    note += "     ·     DQN within 0.05 ticks"
                else:
                    direction = "above" if delta > 0 else "below"
                    note += f"     ·     DQN {abs(delta):.1f} {direction} fixed time"
            self.text(565, 545, note + "     ·     Lower is better", 11, GOLD)
        scale, offset = self.viewport()
        shown = (round(SIZE[0] * scale), round(SIZE[1] * scale))
        self.screen.fill(BG)
        self.screen.blit(self.canvas if shown == SIZE else pygame.transform.smoothscale(self.canvas, shown), offset)
        pygame.display.flip()

    def viewport(self):
        w, h = self.screen.get_size()
        scale = min(w / SIZE[0], h / SIZE[1])
        return scale, ((w - round(SIZE[0] * scale)) // 2, (h - round(SIZE[1] * scale)) // 2)

    def handle(self, event, p):
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            return False
        if p.busy or p.error:
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            scale, (ox, oy) = self.viewport()
            point = ((event.pos[0] - ox) / scale, (event.pos[1] - oy) / scale)
            p.editing = self.field.collidepoint(point)
            p.select_all = p.editing
            if self.minus.collidepoint(point) or self.plus.collidepoint(point):
                delta = 1 if self.plus.collidepoint(point) else -1
                p.epoch_input = str(max(1, int(p.epoch_input or "0") + delta))
            elif self.train.collidepoint(point):
                p.submit()
        elif event.type == pygame.KEYDOWN and p.editing:
            char = getattr(event, "unicode", "")
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                p.submit()
            elif event.key == pygame.K_a and event.mod & pygame.KMOD_CTRL:
                p.select_all = True
            elif event.key in (pygame.K_BACKSPACE, pygame.K_DELETE):
                p.epoch_input = "" if p.select_all else p.epoch_input[:-1]
                p.select_all = False
            elif len(char) == 1 and char in "0123456789":
                typed = ("" if p.select_all else p.epoch_input) + char
                p.epoch_input = typed.lstrip("0") or "0"
                p.select_all = False
        return True

    def close(self):
        pygame.display.quit()


def open_panel(cfg):
    window = PanelWindow()
    session = None
    try:
        session = TrafficPanel(cfg)
        while True:
            for event in pygame.event.get():
                if not window.handle(event, session):
                    return session.worker.run_dir
            session.update(time.monotonic())
            window.draw(session)
            window.clock.tick(cfg["fps"])
    finally:
        try:
            if session is not None:
                session.close()
        finally:
            window.close()
