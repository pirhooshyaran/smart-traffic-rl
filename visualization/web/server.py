"""Single-user dashboard on a random loopback port. All assets are bundled."""
import csv
import io
import json
import secrets
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .session import Session

ROOT = Path(__file__).parent
ASSETS = {"": ("index.html", "text/html"), "style.css": ("style.css", "text/css"),
          "app.js": ("app.js", "text/javascript"), "map.js": ("map.js", "text/javascript")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def route(self):
        if self.headers.get("Host") != self.server.host or not self.path.startswith(self.server.prefix):
            return None
        return self.path[len(self.server.prefix):]

    def headers_for(self, kind, size, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        if filename:
            self.send_header("Content-Disposition", 'attachment; filename="%s"' % filename)
        self.end_headers()

    def reply(self, obj, status=200):
        data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
        self.headers_for("application/json", len(data), status)
        self.wfile.write(data)

    def do_GET(self):
        key, app = self.route(), self.server.app
        if key in ASSETS:
            path, kind = ASSETS[key]
            data = (ROOT / path).read_bytes()
            self.headers_for(kind + "; charset=utf-8", len(data))
            self.wfile.write(data)
        elif key == "state":
            self.reply(app.state())
        elif key == "files":
            self.reply(app.files())
        elif key == "save":
            with app.lock:
                path = app.paths.get(app.epoch)
                epoch = app.epoch
            if not path:
                return self.send_error(404)
            with path.open("rb") as stream:
                self.headers_for("application/octet-stream", path.stat().st_size,
                                 filename="dqn_epoch_%03d.pt" % epoch)
                shutil.copyfileobj(stream, self.wfile)
        elif key == "export":
            output = io.StringIO(newline="")
            with app.lock:
                rows = [dict(row, demand=app.demand, mean_stopped=row["total_waiting_time"]/row["steps"],
                             reward=-row["total_waiting_time"]) for group in app.raw.values() for row in group]
            if rows:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            data = output.getvalue().encode()
            self.headers_for("text/csv", len(data), filename="traffic_comparison.csv")
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        key = self.route()
        if (not key or self.headers.get("Origin") != "http://" + self.server.host or
                self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 16384:
                raise ValueError("Invalid request length.")
            values = json.loads(self.rfile.read(length))
            if key == "films":
                self.reply(self.server.app.films(**values))
            elif key == "quit":
                self.reply({})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.reply(self.server.app.command(key, values))
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass
        except Exception as exc:
            self.reply({"error": str(exc)}, 400)


def make_server(cfg):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.host = "127.0.0.1:%d" % server.server_port
    server.prefix = "/" + secrets.token_urlsafe(24) + "/"
    server.app = Session(cfg)
    return server


def open_panel(cfg):
    with make_server(cfg) as server:
        url = "http://" + server.host + server.prefix
        print("Traffic dashboard:", url, flush=True)
        print("Keep this window open. Use Exit in the dashboard or Ctrl+C here to stop.", flush=True)
        try:
            webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.app.close()
