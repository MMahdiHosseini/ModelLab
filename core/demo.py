"""Demo data: trains small models on bundled data (sklearn digits + a synthetic sentiment set)
so that every page of the platform has something to show. Takes ~20-40 s on a laptop CPU."""
from __future__ import annotations

import io
import zipfile
from typing import Callable

import numpy as np
import pandas as pd

from .autolog import fit

DIGIT_CLASSES = [str(i) for i in range(10)]
SENT_CLASSES = ["negative", "neutral", "positive"]

_POS = "great excellent amazing love lovely wonderful fantastic perfect enjoyed brilliant superb happy delightful best recommend smooth fast friendly".split()
_NEG = "terrible awful horrible hate bad worst disappointing broken useless slow rude poor boring waste refund annoying faulty cheap".split()
_NEU = "okay average normal fine usual standard decent regular acceptable moderate typical mixed fair so-so ordinary".split()
_FILL = "the this product service was it is very really and a with i we they delivery order item experience quality price staff".split()


# ------------------------------------------------------------------ data
def digits_split(seed: int = 0):
    from sklearn.datasets import load_digits

    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)[:, None]  # (N,1,8,8) in [0,1]
    y = d.target.astype(np.int64)
    idx = np.random.default_rng(seed).permutation(len(y))
    n_tr, n_va = int(0.70 * len(y)), int(0.15 * len(y))
    return (x[idx[:n_tr]], y[idx[:n_tr]]), (x[idx[n_tr:n_tr + n_va]], y[idx[n_tr:n_tr + n_va]]), (x[idx[n_tr + n_va:]], y[idx[n_tr + n_va:]])


def make_sentiment(n: int = 1800, seed: int = 0, noise: float = 0.07) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        label = int(rng.integers(0, 3))
        pool = [_NEG, _NEU, _POS][label]
        length = int(rng.integers(5, 12))
        words = [rng.choice(pool) if rng.random() < 0.45 else rng.choice(_FILL) for _ in range(length)]
        if rng.random() < 0.18:  # confusing sentence: a word from another class
            words[int(rng.integers(0, length))] = rng.choice([_NEG, _NEU, _POS][int(rng.integers(0, 3))])
        if rng.random() < noise:
            label = int(rng.integers(0, 3))
        rows.append((" ".join(words), SENT_CLASSES[label]))
    return pd.DataFrame(rows, columns=["text", "label"])


def digits_zip_bytes(n_per_class: int = 25, scale: int = 16) -> bytes:
    """Held-out digits as an ImageFolder zip (class/xxx.png), ready for the Evaluation page."""
    from PIL import Image

    _, _, (xt, yt) = digits_split()
    buf = io.BytesIO()
    counts = {c: 0 for c in range(10)}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for x, y in zip(xt, yt):
            if counts[int(y)] >= n_per_class:
                continue
            im = Image.fromarray((x[0] * 255).astype(np.uint8), "L").resize((8 * scale, 8 * scale), Image.NEAREST)
            b = io.BytesIO()
            im.save(b, "PNG")
            z.writestr(f"{int(y)}/{counts[int(y)]:03d}.png", b.getvalue())
            counts[int(y)] += 1
    return buf.getvalue()


def sentiment_csv_bytes(n: int = 300) -> bytes:
    return make_sentiment(n, seed=123).to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------ models
def _loaders(x, y, xv, yv, bs=64):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    tr = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=bs, shuffle=True)
    va = DataLoader(TensorDataset(torch.from_numpy(xv), torch.from_numpy(yv)), batch_size=256)
    return tr, va


def _cnn(width: int, dropout: float):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(1, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width, width * 2, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
        nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 2 * 4, 10),
    )


def _mlp():
    import torch.nn as nn

    return nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


class BagOfEmbeddings:  # defined lazily to avoid importing torch at module import time
    def __new__(cls, vocab_size: int, dim: int = 32, classes: int = 3):
        import torch
        import torch.nn as nn

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
                self.fc = nn.Linear(dim, classes)

            def forward(self, ids):
                mask = (ids != 0).unsqueeze(-1).float()
                pooled = (self.emb(ids) * mask).sum(1) / mask.sum(1).clamp(min=1)
                return self.fc(pooled)

        return _M()


def seed_demo(progress: Callable[[float, str], None] | None = None) -> list[str]:
    """Train and register the demo models. Returns the created model ids."""
    import torch

    def tick(p: float, msg: str) -> None:
        if progress:
            progress(p, msg)

    torch.manual_seed(0)
    (x, y), (xv, yv), _ = digits_split()
    tr, va = _loaders(x, y, xv, yv)
    img_reg = {"task": "image-classification", "input_size": [8, 8], "channels": 1, "mean": [0.0], "std": [1.0],
               "scale_255": True, "train_samples": len(y)}
    ids: list[str] = []

    jobs = [
        ("digits-cnn-small", lambda: _cnn(8, 0.0), dict(lr=3e-3, epochs=14, opt="adam"), "Small CNN (8-16 filters)"),
        ("digits-cnn-wide", lambda: _cnn(16, 0.2), dict(lr=2e-3, epochs=14, opt="adam"), "Wider CNN with dropout"),
        ("digits-mlp", _mlp, dict(lr=0.03, epochs=10, opt="sgd"), "Baseline MLP trained with SGD"),
    ]
    for i, (name, build, hp, desc) in enumerate(jobs):
        tick(i / 6, f"Training {name} ...")
        torch.manual_seed(i)
        m = build()
        opt = torch.optim.Adam(m.parameters(), hp["lr"]) if hp["opt"] == "adam" else torch.optim.SGD(m.parameters(), hp["lr"], momentum=0.9)
        res = fit(m, tr, va, epochs=hp["epochs"], optimizer=opt, run_name=name, class_names=DIGIT_CLASSES,
                  params={"dataset": "sklearn digits"}, tags=["demo", "digits"],
                  register={"name": name, "description": desc, "tags": ["demo", "digits"], **img_reg}, verbose=False)
        ids.append(res.model_id)

    # learning-rate sweep (runs only, to show off experiment comparison)
    for j, lr in enumerate((0.01, 3e-4)):
        tick((3 + j) / 6, f"Learning-rate sweep lr={lr} ...")
        torch.manual_seed(10 + j)
        m = _cnn(8, 0.0)
        fit(m, tr, va, epochs=14, optimizer=torch.optim.Adam(m.parameters(), lr), run_name=f"sweep-cnn-lr-{lr:g}",
            class_names=DIGIT_CLASSES, params={"dataset": "sklearn digits"}, tags=["demo", "sweep"], verbose=False)

    # text model
    tick(5 / 6, "Training sentiment-bow ...")
    df = make_sentiment()
    cut = int(len(df) * 0.8)
    tokens = lambda s: __import__("re").findall(r"\w+", s.lower())
    vocab = {"<pad>": 0, "<unk>": 1}
    for t in df["text"][:cut]:
        for w in tokens(t):
            vocab.setdefault(w, len(vocab))
    max_len = 16

    def enc(s: str) -> list[int]:
        ids_ = [vocab.get(w, 1) for w in tokens(s)][:max_len]
        return ids_ + [0] * (max_len - len(ids_))

    xs = torch.tensor([enc(s) for s in df["text"]], dtype=torch.long)
    ys = torch.tensor([SENT_CLASSES.index(l) for l in df["label"]], dtype=torch.long)
    from torch.utils.data import DataLoader, TensorDataset

    ttr = DataLoader(TensorDataset(xs[:cut], ys[:cut]), batch_size=64, shuffle=True)
    tva = DataLoader(TensorDataset(xs[cut:], ys[cut:]), batch_size=256)
    torch.manual_seed(5)
    tm = BagOfEmbeddings(len(vocab))
    res = fit(tm, ttr, tva, epochs=16, optimizer=torch.optim.Adam(tm.parameters(), 5e-3), run_name="sentiment-bow",
              class_names=SENT_CLASSES, params={"dataset": "synthetic sentiment"}, tags=["demo", "text"],
              register={"name": "sentiment-bow", "task": "text-classification", "vocab": vocab, "max_len": max_len,
                        "description": "Bag-of-embeddings sentiment classifier", "tags": ["demo", "text"],
                        "train_samples": cut}, verbose=False)
    ids.append(res.model_id)
    tick(1.0, "Done")
    return ids
