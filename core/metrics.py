"""Classification metrics: report, confusion matrix, ROC and PR curves."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

_GRID = np.linspace(0, 1, 201)
_MAX_PR_POINTS = 400


def _valid_class(y_bin: np.ndarray) -> bool:
    return 0 < y_bin.sum() < len(y_bin)


def _roc_for(y_bin: np.ndarray, score: np.ndarray) -> dict[str, Any] | None:
    if not _valid_class(y_bin):
        return None
    fpr, tpr, _ = roc_curve(y_bin, score)
    return {"fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(y_bin, score))}


def _pr_for(y_bin: np.ndarray, score: np.ndarray) -> dict[str, Any] | None:
    if y_bin.sum() == 0:
        return None
    p, r, _ = precision_recall_curve(y_bin, score)
    idx = np.unique(np.linspace(0, len(p) - 1, min(len(p), _MAX_PR_POINTS)).astype(int))
    return {"precision": p[idx], "recall": r[idx], "ap": float(average_precision_score(y_bin, score))}


def compute_report(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = y_prob / np.clip(y_prob.sum(axis=1, keepdims=True), 1e-12, None)
    k = len(class_names)
    if y_prob.shape[1] != k:
        raise ValueError(f"Model outputs {y_prob.shape[1]} classes but {k} class names were given.")
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(k))

    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    roc: dict[str, Any] = {}
    pr: dict[str, Any] = {}
    auc_per = np.full(k, np.nan)
    ap_per = np.full(k, np.nan)
    onehot = np.eye(k, dtype=int)[y_true]
    for i, name in enumerate(class_names):
        c = _roc_for(onehot[:, i], y_prob[:, i])
        if c:
            roc[name] = c
            auc_per[i] = c["auc"]
        d = _pr_for(onehot[:, i], y_prob[:, i])
        if d:
            pr[name] = d
            ap_per[i] = d["ap"]

    # micro average
    m = _roc_for(onehot.ravel(), y_prob.ravel())
    if m:
        roc["micro"] = m
    mp = _pr_for(onehot.ravel(), y_prob.ravel())
    if mp:
        pr["micro"] = mp
    # macro average (mean of interpolated TPR)
    tprs = [np.interp(_GRID, v["fpr"], v["tpr"]) for n, v in roc.items() if n in class_names]
    if tprs:
        roc["macro"] = {"fpr": _GRID, "tpr": np.mean(tprs, axis=0), "auc": float(np.nanmean(auc_per))}
    pgrid = [np.interp(_GRID, v["recall"][::-1], v["precision"][::-1]) for n, v in pr.items() if n in class_names]
    if pgrid:
        pr["macro"] = {"precision": np.mean(pgrid, axis=0), "recall": _GRID, "ap": float(np.nanmean(ap_per))}

    try:
        ll = float(log_loss(y_true, y_prob, labels=labels))
    except Exception:
        ll = float("nan")

    per_class = pd.DataFrame(
        {"Class": class_names, "Precision": p, "Recall": r, "F1": f1, "Support": support, "AUC": auc_per, "AP": ap_per}
    )
    summary = {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else float("nan"),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "auc_macro": float(np.nanmean(auc_per)) if np.isfinite(auc_per).any() else float("nan"),
        "ap_macro": float(np.nanmean(ap_per)) if np.isfinite(ap_per).any() else float("nan"),
        "loss": ll,
    }
    return {
        "summary": summary,
        "per_class": per_class,
        "confusion": cm,
        "roc": roc,
        "pr": pr,
        "class_names": class_names,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def predictions_to_arrays(df: pd.DataFrame, label_col: str, class_names: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (y_true, y_prob, class_names) from a predictions table.

    Expects the label column + one probability column per class named ``prob_<class>`` or exactly ``<class>``.
    """
    if class_names is None:
        cols = [c for c in df.columns if c != label_col]
        class_names = [c[5:] if str(c).startswith("prob_") else str(c) for c in cols]
    prob_cols = []
    for c in class_names:
        if f"prob_{c}" in df.columns:
            prob_cols.append(f"prob_{c}")
        elif c in df.columns:
            prob_cols.append(c)
        else:
            raise ValueError(f"Missing probability column for class '{c}'.")
    y_prob = df[prob_cols].to_numpy(dtype=float)
    labels = df[label_col]
    if pd.api.types.is_numeric_dtype(labels):
        y_true = labels.to_numpy(dtype=int)
    else:
        idx = {c: i for i, c in enumerate(class_names)}
        unknown = sorted(set(labels.astype(str)) - set(idx))
        if unknown:
            raise ValueError(f"Unknown labels in file: {unknown[:5]}")
        y_true = labels.astype(str).map(idx).to_numpy(dtype=int)
    return y_true, y_prob, class_names
