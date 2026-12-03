"""Automatic epoch logging for PyTorch.

    from core.autolog import fit
    result = fit(model, train_loader, val_loader, epochs=20,
                 optimizer=torch.optim.Adam(model.parameters(), 1e-3),
                 run_name="my-cnn", class_names=[...],
                 register={"name": "my-cnn", "task": "image-classification",
                           "input_size": [28, 28], "channels": 1})

Every epoch logs train/val loss, accuracy, F1, precision, recall, learning rate and epoch time
to the experiment tracker (and TensorBoard). With ``register=...`` the best checkpoint is exported
as TorchScript, registered in the model registry and evaluated (confusion matrix / ROC / PR).
"""
from __future__ import annotations

import copy
import tempfile
import warnings
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import registry
from .metrics import compute_report
from .tracking import Run, load_metrics


@dataclass
class FitResult:
    run_id: str
    history: pd.DataFrame
    best_epoch: int
    model_id: str | None = None
    summary: dict[str, Any] | None = None


def _lr(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def _evaluate(model, loader, criterion, device):
    import torch

    model.eval()
    losses, n = 0.0, 0
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            losses += criterion(out, y).item() * len(y)
            n += len(y)
            all_logits.append(out.detach().cpu())
            all_y.append(y.detach().cpu())
    logits = torch.cat(all_logits)
    probs = torch.softmax(logits, dim=1).numpy()
    return losses / max(1, n), probs, torch.cat(all_y).numpy()


def export_torchscript(model, example: Any, path: Path) -> None:
    import torch

    model.eval()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ts = torch.jit.trace(model, example, check_trace=False)
        except Exception:
            ts = torch.jit.script(model)
    ts.save(str(path))


def fit(
    model,
    train_loader,
    val_loader,
    *,
    epochs: int,
    optimizer,
    criterion=None,
    scheduler=None,
    device: str | None = None,
    run_name: str = "run",
    params: dict[str, Any] | None = None,
    class_names: list[str] | None = None,
    tags: list[str] | None = None,
    tensorboard: bool = True,
    grad_clip: float | None = None,
    register: dict[str, Any] | None = None,
    on_epoch_end: Callable[[int, dict[str, float]], None] | None = None,
    verbose: bool = True,
) -> FitResult:
    import torch
    from sklearn.metrics import f1_score, precision_score, recall_score

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    criterion = criterion or torch.nn.CrossEntropyLoss()
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    base_params = {
        "epochs": epochs,
        "optimizer": type(optimizer).__name__,
        "lr": _lr(optimizer),
        "batch_size": getattr(train_loader, "batch_size", None),
        "device": device,
        "model": type(model).__name__,
        "num_params": n_params,
        **(params or {}),
    }
    run = Run(run_name, base_params, tags=tags, total_epochs=epochs, tensorboard=tensorboard)
    best_state, best_val, best_epoch = None, float("inf"), 1
    try:
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            loss_sum, correct, n = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                loss_sum += loss.item() * len(y)
                correct += int((out.argmax(1) == y).sum())
                n += len(y)
            val_loss, probs, y_true = _evaluate(model, val_loader, criterion, device)
            y_pred = probs.argmax(1)
            row = {
                "train_loss": loss_sum / max(1, n),
                "train_acc": correct / max(1, n),
                "val_loss": val_loss,
                "val_acc": float((y_pred == y_true).mean()),
                "val_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "val_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
                "val_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
                "lr": _lr(optimizer),
            }
            if scheduler is not None:
                scheduler.step(val_loss) if "ReduceLROnPlateau" in type(scheduler).__name__ else scheduler.step()
            row["epoch_time"] = time.time() - t0
            run.log_epoch(epoch, **row)
            if val_loss < best_val:
                best_val, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(f"[{run_name}] epoch {epoch:>3}/{epochs}  loss {row['train_loss']:.4f}  "
                      f"val_loss {val_loss:.4f}  val_acc {row['val_acc']:.3f}  val_f1 {row['val_f1']:.3f}")
            if on_epoch_end:
                on_epoch_end(epoch, row)
    except BaseException:
        run.finish("failed")
        raise

    if best_state is not None:
        model.load_state_dict(best_state)
    run.update(best_epoch=best_epoch)

    model_id, summary = None, None
    if register is not None:
        _, probs, y_true = _evaluate(model, val_loader, criterion, device)
        k = probs.shape[1]
        names = class_names or [str(i) for i in range(k)]
        report = compute_report(y_true, probs, names)
        summary = {**report["summary"], "dataset": "validation split"}
        if run.writer is not None and k <= 12:  # PR curves in TensorBoard
            for i, nm in enumerate(names):
                run.writer.add_pr_curve(f"pr_curve/{nm}", (y_true == i).astype(int), probs[:, i], best_epoch)
            run.writer.flush()
        model_id = _register(model, val_loader, names, run, register, n_params, summary, y_true, probs)
        run.update(model_id=model_id)
    run.finish()
    return FitResult(run.id, load_metrics(run.id), best_epoch, model_id, summary)


def _register(model, val_loader, names, run, reg: dict[str, Any], n_params, summary, y_true, probs) -> str:
    import torch

    reg = dict(reg)
    name = reg.pop("name", run.name)
    vocab = reg.pop("vocab", None)
    task = reg.pop("task", "image-classification")
    model_id = registry.new_model_id(name)
    xb = next(iter(val_loader))[0][:1].cpu()
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "weights.pt"
        export_torchscript(model.cpu(), xb, wp)
        vocab_bytes = None
        if vocab is not None:
            import json

            vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode("utf-8")
        meta = registry.ModelMeta(
            id=model_id, name=name, task=task, backend="torchscript", weights_file="weights.pt",
            class_names=names, run_id=run.id, num_params=n_params, output_type="logits", **reg,
        )
        registry.register_model(meta, wp, vocab=vocab_bytes)
    try:  # measure single-sample CPU latency so the Models page can show inference speed
        from .inference import ModelRunner

        runner = ModelRunner(meta)
        registry.update_meta(model_id, latency_ms=runner.benchmark(n=20, warmup=3))
    except Exception:
        pass
    registry.save_eval(model_id, y_true, probs, summary)
    return model_id
