"""Start / stop a TensorBoard server and read scalar curves from event files."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, TB_DIR, TB_HOST, TB_PORT, ensure_dirs

_PID_FILE = DATA_DIR / ".tensorboard.pid"
_LOG_FILE = DATA_DIR / "tensorboard.log"


def is_port_open(port: int = TB_PORT, host: str = TB_HOST) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def start(logdir: Path = TB_DIR, port: int = TB_PORT) -> tuple[bool, str]:
    """Launch TensorBoard in the background. Returns (ok, message)."""
    ensure_dirs()
    if is_port_open(port):
        return True, f"TensorBoard is already running on port {port}."
    cmd = [sys.executable, "-m", "tensorboard.main", "--logdir", str(logdir), "--port", str(port),
           "--host", TB_HOST, "--reload_interval", "5"]
    try:
        log = open(_LOG_FILE, "wb")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    except Exception as e:  # pragma: no cover
        return False, f"Could not start TensorBoard: {e}"
    _PID_FILE.write_text(str(proc.pid))
    for _ in range(40):  # wait up to ~12 s
        if is_port_open(port):
            return True, f"TensorBoard started on port {port}."
        if proc.poll() is not None:
            break
        time.sleep(0.3)
    tail = _LOG_FILE.read_text(errors="ignore")[-600:] if _LOG_FILE.exists() else ""
    return False, f"TensorBoard did not start.\n{tail}"


def stop() -> bool:
    if not _PID_FILE.exists():
        return False
    try:
        os.killpg(int(_PID_FILE.read_text()), signal.SIGTERM)
    except Exception:
        try:
            os.kill(int(_PID_FILE.read_text()), signal.SIGTERM)
        except Exception:
            pass
    _PID_FILE.unlink(missing_ok=True)
    return True


def read_scalars(logdir: Path = TB_DIR) -> pd.DataFrame:
    """Read every scalar from all TensorBoard event files below ``logdir``.

    Returns a long table: run, tag, step, value.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = []
    if not Path(logdir).exists():
        return pd.DataFrame(columns=["run", "tag", "step", "value"])
    dirs = {p.parent for p in Path(logdir).rglob("events.out.tfevents.*")}
    for d in sorted(dirs):
        try:
            acc = EventAccumulator(str(d), size_guidance={"scalars": 0})
            acc.Reload()
            for tag in acc.Tags().get("scalars", []):
                for ev in acc.Scalars(tag):
                    rows.append((str(d.relative_to(logdir)), tag, ev.step, ev.value))
        except Exception:
            continue
    return pd.DataFrame(rows, columns=["run", "tag", "step", "value"])
