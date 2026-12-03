"""Run a registered model on images / text and return class probabilities."""
from __future__ import annotations

import importlib.util
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageOps

from .registry import ModelMeta

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


# ------------------------------------------------------------------ post-processing
def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def to_probs(raw: Any, output_type: str = "auto") -> np.ndarray:
    """Convert raw model output (logits / probabilities / single sigmoid) to (N, K) probabilities."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    arr = arr.reshape(arr.shape[0], -1)
    if output_type == "auto":
        looks_like_probs = arr.min() >= 0 and arr.max() <= 1 and (
            arr.shape[1] == 1 or np.allclose(arr.sum(axis=1), 1.0, atol=1e-3)
        )
        output_type = "probabilities" if looks_like_probs else "logits"
    if arr.shape[1] == 1:  # binary head with a single output
        p = 1 / (1 + np.exp(-arr)) if output_type == "logits" else arr
        return np.hstack([1 - p, p])
    return _softmax(arr) if output_type == "logits" else arr


# ------------------------------------------------------------------ text encoding
def load_vocab(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {tok: i for i, tok in enumerate(data)}
    return {str(k): int(v) for k, v in data.items()}


def encode_text(text: str, vocab: dict[str, int], max_len: int, lowercase: bool, pad_id: int, unk_id: int) -> np.ndarray:
    tokens = _TOKEN_RE.findall(text.lower() if lowercase else text)
    ids = [vocab.get(t, unk_id) for t in tokens][:max_len]
    ids += [pad_id] * (max_len - len(ids))
    return np.asarray(ids, dtype=np.int64)


# ------------------------------------------------------------------ backends
class _TorchScriptBackend:
    def __init__(self, path: Path):
        import torch

        self.torch = torch
        self.model = torch.jit.load(str(path), map_location="cpu").eval()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            out = self.model(self.torch.from_numpy(x))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.detach().cpu().numpy()


class _OnnxBackend:
    def __init__(self, path: Path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        dim0 = inp.shape[0] if inp.shape else None
        self.fixed_batch = dim0 if isinstance(dim0, int) else None  # exported without a dynamic batch axis
        self.dtype = {"tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(double)": np.float64}.get(
            inp.type, np.float32
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(self.dtype, copy=False)
        if self.fixed_batch == 1 and len(x) > 1:  # run row by row
            return np.concatenate([self.sess.run(None, {self.name: x[i : i + 1]})[0] for i in range(len(x))], axis=0)
        return self.sess.run(None, {self.name: x})[0]


class _StateDictBackend:
    def __init__(self, path: Path, module: Any):
        import torch

        if module is None or not hasattr(module, "build_model"):
            raise ValueError("model_def.py must define build_model() for a state_dict model.")
        self.torch = torch
        self.model = module.build_model()
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    ckpt = ckpt[key]
                    break
        self.model.load_state_dict(ckpt)
        self.model.eval()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            out = self.model(self.torch.from_numpy(x))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.detach().cpu().numpy()


def _load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(f"modellab_user_{path.parent.name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ runner
class ModelRunner:
    def __init__(self, meta: ModelMeta):
        self.meta = meta
        self.module = _load_module(meta.dir / meta.custom_file) if meta.custom_file else None
        path = meta.weights_path
        if meta.backend == "torchscript":
            self.backend: Callable[[np.ndarray], np.ndarray] = _TorchScriptBackend(path)
        elif meta.backend == "onnx":
            self.backend = _OnnxBackend(path)
        elif meta.backend == "pytorch":
            self.backend = _StateDictBackend(path, self.module)
        else:
            raise ValueError(f"Unknown backend: {meta.backend}")
        self.vocab = load_vocab(meta.dir / meta.vocab_file) if meta.vocab_file else {}

    # -- pre-processing -------------------------------------------------
    def preprocess_image(self, img: Image.Image, invert: bool = False) -> np.ndarray:
        hook = getattr(self.module, "preprocess_image", None)
        if hook:
            return np.asarray(hook(img), dtype=np.float32)
        m = self.meta
        img = ImageOps.exif_transpose(img)
        img = img.convert("L" if m.channels == 1 else "RGB")
        if invert:
            img = ImageOps.invert(img)
        h, w = m.input_size
        img = img.resize((int(w), int(h)), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[..., None]
        if m.scale_255:
            arr = arr / 255.0
        mean = np.asarray(m.mean, dtype=np.float32).reshape(1, 1, -1)
        std = np.asarray(m.std, dtype=np.float32).reshape(1, 1, -1)
        arr = (arr - mean) / std
        return arr.transpose(2, 0, 1)[None].astype(np.float32)

    def preprocess_text(self, text: str) -> np.ndarray:
        hook = getattr(self.module, "preprocess_text", None)
        if hook:
            return np.asarray(hook(text))
        m = self.meta
        return encode_text(text, self.vocab, m.max_len, m.lowercase, m.pad_id, m.unk_id)[None]

    def token_stats(self, text: str) -> tuple[int, int]:
        """(tokens found in the vocabulary, total tokens) - handy to debug text models."""
        toks = _TOKEN_RE.findall(text.lower() if self.meta.lowercase else text)
        return sum(t in self.vocab for t in toks), len(toks)

    # -- prediction -----------------------------------------------------
    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        return to_probs(self.backend(batch), self.meta.output_type)

    def predict_image(self, img: Image.Image, invert: bool = False) -> np.ndarray:
        return self.predict_batch(self.preprocess_image(img, invert))[0]

    def predict_text(self, text: str) -> np.ndarray:
        return self.predict_batch(self.preprocess_text(text))[0]

    def predict_many(self, items: Sequence[Any], batch_size: int = 64, progress: Callable[[float], None] | None = None) -> np.ndarray:
        """Predict a list of PIL images or strings. Returns (N, K) probabilities."""
        out: list[np.ndarray] = []
        is_image = self.meta.task == "image-classification"
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            if is_image:
                batch = np.concatenate([self.preprocess_image(im) for im in chunk], axis=0)
            else:
                batch = np.concatenate([self.preprocess_text(t) for t in chunk], axis=0)
            out.append(self.predict_batch(batch))
            if progress:
                progress(min(1.0, (i + len(chunk)) / max(1, len(items))))
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.meta.num_classes))

    # -- benchmark ------------------------------------------------------
    def benchmark(self, n: int = 30, warmup: int = 5) -> float:
        """Median single-sample latency in milliseconds."""
        m = self.meta
        if m.task == "image-classification":
            sample = np.random.rand(1, m.channels, int(m.input_size[0]), int(m.input_size[1])).astype(np.float32)
        else:
            sample = np.ones((1, m.max_len), dtype=np.int64)
        for _ in range(warmup):
            self.backend(sample)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.backend(sample)
            times.append((time.perf_counter() - t0) * 1000)
        return float(statistics.median(times))
