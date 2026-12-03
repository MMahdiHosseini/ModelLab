"""Experiment tracking: every epoch is appended to data/runs/<run_id>/metrics.jsonl.

    from core.tracking import Run
    with Run("my-experiment", params={"lr": 1e-3}) as run:
        for epoch in range(10):
            run.log_epoch(epoch, train_loss=0.5, val_loss=0.6, val_acc=0.8, val_f1=0.79)
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RUNS_DIR, TB_DIR, ensure_dirs

STALE_AFTER_SECONDS = 180  # a "running" run without heartbeat for this long is shown as stopped
_SPLITS = ("train", "val", "valid", "validation", "test", "eval")


# ------------------------------------------------------------------ metric naming helpers
def split_metric(key: str) -> tuple[str, str | None]:
    """'val_loss' -> ('loss', 'val'); 'acc/train' -> ('acc', 'train'); 'lr' -> ('lr', None)."""
    low = key.lower()
    for sep in ("_", "/"):
        for s in _SPLITS:
            if low.startswith(s + sep):
                return key[len(s) + 1 :], s
            if low.endswith(sep + s):
                return key[: -len(s) - 1], s
    return key, None


_PRETTY = {"loss": "Loss", "acc": "Accuracy", "accuracy": "Accuracy", "f1": "F1 score", "f1_macro": "F1 score (macro)",
           "precision": "Precision", "recall": "Recall", "lr": "Learning rate", "auc": "AUC", "time": "Epoch time (s)",
           "epoch_time": "Epoch time (s)"}


def pretty_metric(name: str) -> str:
    return _PRETTY.get(name.lower(), name.replace("_", " ").capitalize())


def group_metrics(columns: list[str]) -> dict[str, dict[str, str]]:
    """Group metric columns into charts: {'loss': {'train': 'train_loss', 'val': 'val_loss'}, ...}."""
    groups: dict[str, dict[str, str]] = {}
    for c in columns:
        if c in ("epoch", "time", "step"):
            continue
        base, split = split_metric(c)
        groups.setdefault(base, {})[split or "value"] = c
    return groups


def _clean(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    return f if math.isfinite(f) else None


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


# ------------------------------------------------------------------ Run (writer)
class Run:
    """Tracks one training run. Safe to use from any process (the UI only reads the files)."""

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        *,
        tags: list[str] | None = None,
        notes: str = "",
        total_epochs: int | None = None,
        model_id: str | None = None,
        tensorboard: bool = True,
        run_id: str | None = None,
    ):
        ensure_dirs()
        self.id = run_id or new_run_id()
        self.dir = RUNS_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.tb_name = f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', name).strip('-')[:40] or 'run'}-{self.id[-4:]}"
        self.meta: dict[str, Any] = {
            "id": self.id,
            "name": name,
            "status": "running",
            "created_at": time.time(),
            "updated_at": time.time(),
            "finished_at": None,
            "params": {k: _jsonable(v) for k, v in (params or {}).items()},
            "tags": tags or [],
            "notes": notes,
            "total_epochs": total_epochs,
            "model_id": model_id,
            "tb_name": self.tb_name if tensorboard else None,
        }
        self._writer = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(log_dir=str(TB_DIR / self.tb_name))
            except Exception:
                self.meta["tb_name"] = None
        self._save()

    # -- logging --------------------------------------------------------
    def log_epoch(self, epoch: int, **metrics: Any) -> None:
        row = {"epoch": int(epoch), "time": time.time(), **{k: _clean(v) for k, v in metrics.items()}}
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if self._writer is not None:
            for k, v in row.items():
                if k in ("epoch", "time") or v is None:
                    continue
                base, split = split_metric(k)
                tag = f"{base}/{split}" if split else base
                self._writer.add_scalar(tag, v, int(epoch))
            self._writer.flush()
        self._save()

    log_metrics = log_epoch

    def update(self, **fields: Any) -> None:
        self.meta.update({k: _jsonable(v) for k, v in fields.items()})
        self._save()

    def add_params(self, **params: Any) -> None:
        self.meta["params"].update({k: _jsonable(v) for k, v in params.items()})
        self._save()

    @property
    def writer(self):
        """The underlying TensorBoard SummaryWriter (or None)."""
        return self._writer

    def finish(self, status: str = "finished") -> None:
        self.meta["status"] = status
        self.meta["finished_at"] = time.time()
        self._save()
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None

    def _save(self) -> None:
        self.meta["updated_at"] = time.time()
        _write_json(self.dir / "meta.json", self.meta)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish("failed" if exc_type else "finished")


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)


# ------------------------------------------------------------------ readers (used by the UI)
def _effective_status(meta: dict[str, Any]) -> str:
    if meta.get("status") == "running" and time.time() - meta.get("updated_at", 0) > STALE_AFTER_SECONDS:
        return "stopped"
    return meta.get("status", "finished")


def get_run(run_id: str | None) -> dict[str, Any] | None:
    if not run_id:
        return None
    p = RUNS_DIR / run_id / "meta.json"
    if not p.exists():
        return None
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    meta["status"] = _effective_status(meta)
    return meta


def list_runs() -> list[dict[str, Any]]:
    ensure_dirs()
    runs = []
    for p in RUNS_DIR.glob("*/meta.json"):
        m = get_run(p.parent.name)
        if m:
            runs.append(m)
    return sorted(runs, key=lambda m: m.get("created_at", 0), reverse=True)


def load_metrics(run_id: str) -> pd.DataFrame:
    p = RUNS_DIR / run_id / "metrics.jsonl"
    rows = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:  # half-written line while training is running
                continue
    if not rows:
        return pd.DataFrame(columns=["epoch"])
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset="epoch", keep="last").sort_values("epoch").reset_index(drop=True)
    return df


def metrics_stamp(run_id: str) -> float:
    p = RUNS_DIR / run_id / "metrics.jsonl"
    return p.stat().st_mtime if p.exists() else 0.0


def best_epoch(df: pd.DataFrame) -> dict[str, Any] | None:
    """Best epoch by val loss (or train loss as a fallback)."""
    for col in ("val_loss", "val/loss", "loss/val", "valid_loss", "train_loss", "loss"):
        if col in df.columns and df[col].notna().any():
            i = df[col].idxmin()
            return {"epoch": int(df.loc[i, "epoch"]), "metric": col, "value": float(df.loc[i, col])}
    return None


def delete_run(run_id: str) -> None:
    meta = get_run(run_id)
    d = RUNS_DIR / run_id
    if d.exists() and d.parent == RUNS_DIR:
        shutil.rmtree(d, ignore_errors=True)
    if meta and meta.get("tb_name"):
        t = TB_DIR / meta["tb_name"]
        if t.exists() and t.parent == TB_DIR:
            shutil.rmtree(t, ignore_errors=True)


def import_run_from_csv(name: str, df: pd.DataFrame, params: dict[str, Any] | None = None, tensorboard: bool = True) -> str:
    """Create a finished run from a table with an 'epoch' column (or one row per epoch)."""
    df = df.copy()
    if "epoch" not in df.columns:
        df.insert(0, "epoch", range(1, len(df) + 1))
    run = Run(name, params, total_epochs=len(df), tensorboard=tensorboard, tags=["imported"])
    for _, row in df.iterrows():
        vals = {k: row[k] for k in df.columns if k != "epoch" and pd.api.types.is_number(row[k])}
        run.log_epoch(int(row["epoch"]), **vals)
    run.finish()
    return run.id
