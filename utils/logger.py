"""Per-run outputs; CSV files are closed after each batch to support live reading."""
import csv
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def new_directory(root, prefix):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path(tempfile.mkdtemp(prefix=prefix + "_" + stamp + "_", dir=str(root))).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")


def append_rows(path, rows):
    if not rows:
        return
    with path.open("a", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf8") as stream:
        lines = stream.readlines()
    # The live dashboard can read while the worker is appending a batch.
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines.pop()
    return list(csv.DictReader(lines))
