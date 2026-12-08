"""Pygame owns the UI thread. Frames are read-only simulation snapshots."""
import time

import pygame

from environment.network import ROUTES

CENTERS = ((224, 232), (424, 232), (224, 432), (424, 432))
VECTORS = ((0, 1), (0, -1), (-1, 0), (1, 0))
CAR_COLORS = ((247, 192, 99), (113, 208, 222), (215, 241, 188), (214, 167, 226))


def car_position(route, cell, length):
    x, y = CENTERS[ROUTES[route][0]]
    dx, dy = VECTORS[route // 2]
    distance = 200 * ((cell + .5) / length - 1)
    return round(x + dx * distance - dy * 6), round(y + dy * distance + dx * 6)


def draw_network(surf, frame, font, previous=None, fraction=1.0):
    """Draw the shared 2×2 traffic view into an existing Pygame surface."""
    for x, y in CENTERS:
        pygame.draw.line(surf, (54, 62, 68), (24, y), (624, y), 28)
        pygame.draw.line(surf, (54, 62, 68), (x, 32), (x, 632), 28)
    for i in range(30, 625, 22):
        for x in (224, 424):
            pygame.draw.line(surf, (145, 146, 129), (x, i), (x, i + 8))
        for y in (232, 432):
            pygame.draw.line(surf, (145, 146, 129), (i, y), (i + 8, y))
    for i, ((x, y), state) in enumerate(zip(CENTERS, frame["signals"])):
        pygame.draw.rect(surf, (54, 62, 68), (x - 14, y - 14, 29, 29))
        surf.blit(font.render("I%d" % (i + 1), True, (225, 235, 239)), (x + 22, y - 48))
        for direction, (dx, dy) in enumerate(VECTORS):
            axis = "NS" if direction < 2 else "EW"
            color = (226, 92, 86)
            if state == "GREEN_" + axis:
                color = (105, 219, 149)
            if state == "YELLOW_" + axis:
                color = (254, 205, 91)
            pos = (x - dx * 20 - dy * 19, y - dy * 20 + dx * 19)
            pygame.draw.circle(surf, color, pos, 5)
    before = {i: c for i, _, c in previous["cars"]} if previous and fraction < 1 else {}
    for identifier, route, cell in frame["cars"]:
        start = before.get(identifier, cell)
        pos = car_position(route, start + (cell - start) * fraction, frame["length"])
        body = max(1, min(11, int(200 / frame["length"]) - 2))
        size = (7, body) if route < 4 else (body, 7)
        rect = pygame.Rect(0, 0, *size)
        rect.center = pos
        pygame.draw.rect(surf, CAR_COLORS[route // 2], rect, border_radius=2)


class Viewer:
    def __init__(self, cfg, mode):
        pygame.display.init()
        pygame.font.init()
        self.surface = pygame.display.set_mode((1030, 665))
        pygame.display.set_caption("Traffic signal control | " + mode)
        self.title = pygame.font.Font(None, 34)
        self.font = pygame.font.Font(None, 23)
        self.small = pygame.font.Font(None, 19)
        self.clock = pygame.time.Clock()
        self.fps = cfg["fps"]
        self.mode = mode

    def pump(self):
        keys = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                keys.append("quit")
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    keys.append("quit")
                elif event.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
                    keys.append("+")
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    keys.append("-")
                else:
                    keys.append(pygame.key.name(event.key))
        return keys

    def text(self, x, y, message, font=None, color=(225, 235, 239)):
        self.surface.blit((font or self.font).render(str(message), True, color), (x, y))

    def draw(self, frame, status, controls=(), previous=None, fraction=1.0, visible=True, chart=None):
        surf = self.surface
        surf.fill((21, 42, 45))
        if chart is not None:
            surf.blit(chart, (0, 0))
        elif visible and frame:
            draw_network(surf, frame, self.small, previous, fraction)
        else:
            self.text(45, 260, "Waiting for traffic" if visible else "Live drawing disabled", self.title)
        pygame.draw.rect(surf, (23, 32, 45), (650, 0, 380, 665))
        self.text(675, 24, self.mode, self.title)
        y = 73
        details = {}
        if frame:
            m = frame["metrics"]
            details = {"scenario": frame["scenario"], "simulation step": m["steps"],
                       "on road / pending": "%d / %d" % (m["in_network"], m["pending"]),
                       "stopped / exited": "%d / %d" % (m["stopped"], m["vehicles_exited"]),
                       "average wait": round(m["average_waiting_time"], 2),
                       "average queue": round(m["average_queue_length"], 2)}
        details.update(status)
        for key, value in details.items():
            self.text(675, y, key.capitalize(), self.small, (153, 182, 197))
            self.text(845, y, str(value) if value is not None else "—", self.small)
            y += 23
        for index, line in enumerate(controls):
            self.text(675, 530 + index * 23, line, self.small)
        pygame.display.flip()

    def close(self):
        pygame.display.quit()


def change_speed(current, key):
    return max(.125, min(64., current * (2 if key == "+" else .5)))


def run_screen(cfg, factory, selection, mode):
    """factory(selection) returns (network, step function, label, close callback)."""
    viewer = Viewer(cfg, mode)
    speed = cfg["simulation_speed"]
    paused = False
    close = None
    try:
        while True:
            if close:
                close()
            net, step, label, close = factory(selection)
            previous = frame = net.snapshot()
            last = time.monotonic()
            while True:
                keys = viewer.pump()
                if "quit" in keys:
                    return net.metrics()
                restart = False
                for key in keys:
                    if key == "space":
                        paused = not paused
                        last = time.monotonic()
                    elif key in ("+", "-"):
                        speed = change_speed(speed, key)
                    elif key in ("r", "n", "[", "]", "c"):
                        if key == "n":
                            selection["scenario_index"] += 1
                        elif key == "c":
                            selection["model_index"] += 1
                        elif key in ("[", "]"):
                            selection["seed"] = (selection["seed"] + (1 if key == "]" else -1)) % (2 ** 31)
                        restart = True
                if restart:
                    break
                now = time.monotonic()
                interval = 1.0 / (8 * speed)
                if not paused and net.tick < cfg["max_steps"] and now - last >= interval:
                    # Catch up at high speed while processing window events every frame.
                    ticks = min(int((now - last) / interval), cfg["max_steps"] - net.tick, 32)
                    for _ in range(ticks):
                        previous = frame
                        step()
                        frame = net.snapshot()
                    last += ticks * interval
                done = net.tick >= cfg["max_steps"]
                state = "Finished" if done else ("Paused" if paused else "Running")
                status = {"controller": label, "seed": selection["seed"], "speed": "%gx" % speed, "status": state}
                controls = ["Space  Pause / resume     R  Restart", "+ / -  Speed     N  Next scenario",
                            "[ / ]  Change seed     Esc  Close"]
                if mode == "Checkpoint playback":
                    controls.append("C  Next checkpoint")
                fraction = 1.0 if paused or done else min(1., (now - last) / interval)
                viewer.draw(frame, status, controls, previous, fraction)
                viewer.clock.tick(viewer.fps)
    finally:
        if close:
            close()
        viewer.close()
