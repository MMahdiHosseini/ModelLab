"""File-based model registry.

data/models/<model_id>/
    meta.json        model metadata (see ModelMeta)
    weights.<ext>    the trained weights
    vocab.json       (text models) token -> id
    model_def.py     (optional) build_model() / custom pre-processing hooks
    eval.npz         (optional) saved evaluation: y_true, y_prob
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .config import MODELS_DIR, ensure_dirs


@dataclass
class ModelMeta:
    id: str
    name: str
    task: str                        # image-classification | text-classification
    backend: str                     # torchscript | onnx | pytorch
    weights_file: str
    class_names: list[str]
    created_at: float = field(default_factory=time.time)
    description: str = ""
    tags: list[str] = field(default_factory=list)
    output_type: str = "auto"        # auto | logits | probabilities
    # image options
    input_size: list[int] = field(default_factory=lambda: [224, 224])  # H, W
    channels: int = 3
    mean: list[float] = field(default_factory=lambda: [0.0])
    std: list[float] = field(default_factory=lambda: [1.0])
    scale_255: bool = True
    # text options
    vocab_file: str | None = None
    max_len: int = 128
    pad_id: int = 0
    unk_id: int = 1
    lowercase: bool = True
    # extras
    custom_file: str | None = None   # model_def.py
    run_id: str | None = None        # linked experiment run
    num_params: int | None = None
    size_bytes: int | None = None
    train_samples: int | None = None
    latency_ms: float | None = None  # measured by the benchmark
    eval_summary: dict[str, Any] | None = None

    @property
    def dir(self) -> Path:
        return MODELS_DIR / self.id

    @property
    def weights_path(self) -> Path:
        return self.dir / self.weights_file

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


# ------------------------------------------------------------------ helpers
def slugify(text: str) -> str:
    s = re.sub(r"[^\w\-]+", "-", text.strip().lower(), flags=re.UNICODE).strip("-")
    return s or "model"


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _from_dict(d: dict[str, Any]) -> ModelMeta:
    names = {f.name for f in fields(ModelMeta)}
    return ModelMeta(**{k: v for k, v in d.items() if k in names})


# ------------------------------------------------------------------ CRUD
def new_model_id(name: str) -> str:
    return f"{slugify(name)[:40]}-{uuid.uuid4().hex[:6]}"


def list_models() -> list[ModelMeta]:
    ensure_dirs()
    out: list[ModelMeta] = []
    for p in MODELS_DIR.glob("*/meta.json"):
        try:
            out.append(_from_dict(json.loads(p.read_text(encoding="utf-8"))))
        except Exception:
            continue
    return sorted(out, key=lambda m: m.created_at, reverse=True)


def get_model(model_id: str | None) -> ModelMeta | None:
    if not model_id:
        return None
    p = MODELS_DIR / model_id / "meta.json"
    if not p.exists():
        return None
    try:
        return _from_dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return None


def save_meta(meta: ModelMeta) -> None:
    meta.dir.mkdir(parents=True, exist_ok=True)
    _write_json(meta.dir / "meta.json", asdict(meta))


def register_model(
    meta: ModelMeta,
    weights: bytes | Path | str,
    *,
    vocab: bytes | Path | str | None = None,
    model_def: bytes | Path | str | None = None,
) -> ModelMeta:
    """Copy the files into the registry and write meta.json."""
    ensure_dirs()
    meta.dir.mkdir(parents=True, exist_ok=True)

    def _put(src: bytes | Path | str, dest: Path) -> None:
        if isinstance(src, (bytes, bytearray)):
            dest.write_bytes(bytes(src))
        else:
            shutil.copyfile(src, dest)

    _put(weights, meta.weights_path)
    if vocab is not None:
        meta.vocab_file = "vocab.json"
        _put(vocab, meta.dir / meta.vocab_file)
    if model_def is not None:
        meta.custom_file = "model_def.py"
        _put(model_def, meta.dir / meta.custom_file)
    meta.size_bytes = meta.weights_path.stat().st_size
    save_meta(meta)
    return meta


def update_meta(model_id: str, **changes: Any) -> ModelMeta | None:
    meta = get_model(model_id)
    if meta is None:
        return None
    for k, v in changes.items():
        setattr(meta, k, v)
    save_meta(meta)
    return meta


def delete_model(model_id: str) -> None:
    d = MODELS_DIR / model_id
    if d.exists() and d.is_dir() and d.parent == MODELS_DIR:
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ evaluation storage
def save_eval(model_id: str, y_true: np.ndarray, y_prob: np.ndarray, summary: dict[str, Any]) -> None:
    d = MODELS_DIR / model_id
    tmp = d / f"eval.{uuid.uuid4().hex[:6]}.tmp.npz"
    np.savez_compressed(tmp, y_true=np.asarray(y_true, dtype=np.int64), y_prob=np.asarray(y_prob, dtype=np.float32))
    os.replace(tmp, d / "eval.npz")
    summary = {**summary, "at": time.time()}
    update_meta(model_id, eval_summary=summary)


def load_eval(model_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    p = MODELS_DIR / model_id / "eval.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return z["y_true"], z["y_prob"]


def eval_stamp(model_id: str) -> float:
    """Cache key helper: modification time of eval.npz (0 if none)."""
    p = MODELS_DIR / model_id / "eval.npz"
    return p.stat().st_mtime if p.exists() else 0.0
