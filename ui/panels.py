"""Page sections shared by several views: playground, training curves, evaluation."""
from __future__ import annotations

import io
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from core import registry, tracking
from core.registry import ModelMeta
from . import charts
from .components import callout, empty_state, esc, icon, kpi, kpi_grid, pred_rows, side_title
from .state import report_for, runner_for

IMG_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"]
PLOT = dict(width="stretch", theme=None, config=charts.CONFIG)


def plot(fig, key: str) -> None:
    st.plotly_chart(fig, key=key, **PLOT)


# ================================================================== Playground
def open_image(file) -> Image.Image:
    im = Image.open(io.BytesIO(file.getvalue()))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def _result_card(meta: ModelMeta, probs: np.ndarray, ms: float, threshold: float, top_k: int, extra: dict[str, Any], key: str) -> None:
    names = meta.class_names
    top = int(np.argmax(probs))
    above = int((probs >= threshold).sum())
    with st.container(key=f"card-res-{key}"):
        st.html(
            side_title("Prediction", "Class with the highest probability.")
            + f'<div class="big-result">{esc(names[top])}<small>{probs[top] * 100:.1f}%</small></div>'
            + f'<div style="margin:.55rem 0 .6rem">'
              f'<span class="chip">⏱ {ms:.1f} ms</span><span class="chip">{above} class(es) ≥ {threshold:.2f}</span>'
              f'{"".join(f"<span class=chip>{esc(k)}</span>" for k in extra.get("chips", []))}</div>'
            + pred_rows(names, probs, threshold=threshold, top_k=top_k)
        )
        payload = {"model": meta.name, "prediction": names[top], "confidence": float(probs[top]), "latency_ms": round(ms, 3),
                   "probabilities": {n: round(float(p), 6) for n, p in zip(names, probs)}, **extra.get("json", {})}
        c1, c2 = st.columns(2)
        with c1:
            with st.popover("JSON", icon=":material/data_object:", width="stretch"):
                st.json(payload)
        with c2:
            st.download_button("Save", json.dumps(payload, indent=2, ensure_ascii=False), file_name="prediction.json",
                               mime="application/json", icon=":material/download:", width="stretch", key=f"dl-{key}")


def playground_panel(meta: ModelMeta, key: str = "pg") -> None:
    try:
        with st.spinner("Loading model…"):
            runner = runner_for(meta)
    except Exception as e:
        st.error(f"Could not load this model: {e}")
        return
    if meta.task == "image-classification":
        _image_playground(meta, runner, key)
    else:
        _text_playground(meta, runner, key)


def _settings(meta: ModelMeta, key: str) -> tuple[float, int]:
    with st.container(key=f"card-set-{key}"):
        st.html(side_title("Confidence", "Classes below this probability are greyed out."))
        thr = st.slider("Confidence", 0.0, 1.0, 0.5, 0.01, key=f"{key}-thr", label_visibility="collapsed")
        k = meta.num_classes
        top_k = st.slider("Top predictions", 1, min(10, k), min(5, k), key=f"{key}-topk") if k > 1 else 1
    return thr, top_k


def _image_playground(meta: ModelMeta, runner, key: str) -> None:
    left, right = st.columns([2.5, 1.05], gap="medium")
    with left:
        mode = st.segmented_control("Input", ["Upload", "Camera"], default="Upload", key=f"{key}-mode", label_visibility="collapsed")
        files = []
        if mode == "Camera":
            cam = st.camera_input("Take a picture", key=f"{key}-cam")
            files = [cam] if cam else []
        else:
            up = st.file_uploader("Upload new image — drop here or browse files", type=IMG_TYPES, accept_multiple_files=True, key=f"{key}-files")
            files = list(up or [])
    with right:
        thr, top_k = _settings(meta, key)
        invert = st.toggle("Invert colors", False, key=f"{key}-inv", help="Useful when your input is dark-on-light but the model was trained on light-on-dark (e.g. MNIST).")

    if not files:
        with left:
            empty_state("Drop an image to see the model output", "Predictions appear instantly, with an animated confidence breakdown per class.", "image")
        return

    names = [f.name for f in files]
    with left:
        idx = 0
        if len(files) > 1:
            pick = st.pills("Inspect image", names, default=names[0], key=f"{key}-pick", label_visibility="collapsed")
            idx = names.index(pick) if pick in names else 0
        img = open_image(files[idx])
        x_img = ImageOps.invert(img) if invert else img
        t0 = time.perf_counter()
        probs = runner.predict_image(x_img)
        ms = (time.perf_counter() - t0) * 1000
        sig = abs(hash((names[idx], files[idx].size, invert)))
        with st.container(key=f"scan-{key}-{sig}"):
            st.image(img, width=int(min(760, max(380, img.width))), caption=f"{names[idx]} · {img.width}×{img.height}px → model input {meta.input_size[1]}×{meta.input_size[0]}")
    with right:
        _result_card(meta, probs, ms, thr, top_k, {"json": {"file": names[idx]}}, key)

    if len(files) > 1:
        with left:
            with st.expander(f"Batch results ({len(files)} images)", expanded=True):
                imgs = [open_image(f) for f in files]
                imgs = [ImageOps.invert(i) for i in imgs] if invert else imgs
                P = runner.predict_many(imgs)
                df = pd.DataFrame({"file": names, "prediction": [meta.class_names[i] for i in P.argmax(1)], "confidence": P.max(1)})
                st.dataframe(df, hide_index=True, width="stretch",
                             column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.3f")})
                st.download_button("Download CSV", df.to_csv(index=False), "predictions.csv", "text/csv", icon=":material/download:", key=f"{key}-batchdl")


def _text_playground(meta: ModelMeta, runner, key: str) -> None:
    left, right = st.columns([2.2, 1.2], gap="medium")
    with right:
        thr, top_k = _settings(meta, key)
    with left:
        with st.container(key=f"card-in-{key}"):
            st.html(side_title("Input text"))
            text = st.text_area("Text", height=170, key=f"{key}-text", label_visibility="collapsed",
                                placeholder="Type or paste a sentence, then press Ctrl+Enter…")
        with st.expander("Batch predictions from a CSV file"):
            up = st.file_uploader("CSV with a text column", type=["csv"], key=f"{key}-csv")
            if up:
                df = pd.read_csv(up)
                col = st.selectbox("Text column", list(df.columns), key=f"{key}-csvcol")
                if st.button("Run on all rows", key=f"{key}-runall", type="primary"):
                    P = runner.predict_many(df[col].astype(str).tolist())
                    out = df.copy()
                    out["prediction"] = [meta.class_names[i] for i in P.argmax(1)]
                    out["confidence"] = P.max(1)
                    st.dataframe(out, hide_index=True, width="stretch",
                                 column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.3f")})
                    st.download_button("Download CSV", out.to_csv(index=False), "predictions.csv", "text/csv", icon=":material/download:", key=f"{key}-csvdl")
    if not text.strip():
        with right:
            empty_state("Waiting for input", "Write some text and the output of the model shows up here.", "text")
        return
    t0 = time.perf_counter()
    probs = runner.predict_text(text)
    ms = (time.perf_counter() - t0) * 1000
    known, total = runner.token_stats(text) if runner.vocab else (0, 0)
    chips = [f"{known}/{total} tokens in vocab"] if total else []
    with right:
        _result_card(meta, probs, ms, thr, top_k, {"chips": chips, "json": {"text": text}}, key)


# ================================================================== Training curves
_ORDER = ["loss", "acc", "accuracy", "f1", "f1_macro", "precision", "recall", "auc"]
_SPLIT_STYLE = {"train": ("#f4f4f5", "dot"), "val": ("#6cdda9", "solid"), "valid": ("#6cdda9", "solid"), "validation": ("#6cdda9", "solid"),
                "test": ("#bef264", "dash"), "eval": ("#bef264", "dash"), "value": ("#6cdda9", "solid")}
_SPLIT_DASH = {"train": "dot", "val": "solid", "valid": "solid", "validation": "solid", "test": "dash", "eval": "dash", "value": "solid"}


def _group_order(g: str) -> tuple[int, str]:
    low = g.lower()
    return (_ORDER.index(low) if low in _ORDER else 50, low)


def training_charts(runs: dict[str, pd.DataFrame], key: str, cols: int = 2, height: int = 330, live: bool = False) -> None:
    """Draw one chart per metric group. One run -> colour per split; several runs -> colour per run, dash per split."""
    runs = {k: v for k, v in runs.items() if len(v)}
    if not runs:
        empty_state("No epochs logged yet", "As soon as the first epoch is logged the curves will appear here.", "chart")
        return
    groups: dict[str, dict[str, dict[str, str]]] = {}
    for label, df in runs.items():
        for g, splits in tracking.group_metrics(list(df.columns)).items():
            groups.setdefault(g, {})[label] = splits
    ordered = sorted(groups, key=_group_order)
    multi = len(runs) > 1
    labels = list(runs)
    for row_start in range(0, len(ordered), cols):
        cs = st.columns(cols, gap="medium")
        for c, g in zip(cs, ordered[row_start : row_start + cols]):
            traces = []
            for ri, label in enumerate(labels):
                splits = groups[g].get(label, {})
                df = runs[label]
                for split, col in splits.items():
                    if col not in df or df[col].notna().sum() == 0:
                        continue
                    d = df[["epoch", col]].dropna()
                    if multi:
                        traces.append(dict(name=f"{label} · {split}" if len(splits) > 1 else label, x=d["epoch"], y=d[col],
                                           color=charts.color(ri), dash=_SPLIT_DASH.get(split, "solid"), group=label))
                    else:
                        colr, dash = _SPLIT_STYLE.get(split, ("#6cdda9", "solid"))
                        traces.append(dict(name=split if split != "value" else tracking.pretty_metric(g), x=d["epoch"], y=d[col], color=colr, dash=dash))
            if traces:
                with c:
                    with st.container(key=f"{'live' if live else 'ch'}-{key}-{g}"):
                        plot(charts.line_fig(traces, tracking.pretty_metric(g), height=height), f"{key}-{g}")


def training_panel(meta: ModelMeta, key: str = "tp") -> None:
    run = tracking.get_run(meta.run_id)
    if not run:
        empty_state("No training run linked", "Link an experiment run to this model (⋮ menu) or train it with core.autolog.fit() to see its curves.", "chart")
        return
    df = tracking.load_metrics(run["id"])
    b = tracking.best_epoch(df)
    st.html(f'<div style="margin-bottom:.6rem"><span class="chip">run: {esc(run["name"])}</span><span class="chip">{len(df)} epochs</span>'
            + (f'<span class="chip">best epoch {b["epoch"]} ({esc(b["metric"])} {b["value"]:.4f})</span>' if b else "") + "</div>")
    training_charts({run["name"]: df}, key)


# ================================================================== Evaluation
def _curve_options(rep: dict[str, Any], kind: str) -> tuple[list[str], list[str]]:
    names = rep["class_names"]
    avail = [n for n in rep[kind] if n in names]
    extras = [n for n in ("micro", "macro") if n in rep[kind]]
    options = extras + avail
    default = extras if len(names) > 2 else ([names[1]] if len(names) > 1 and names[1] in avail else avail[:1])
    return options, default or options[:1]


def eval_kpis(summary: dict[str, Any]) -> None:
    kpi_grid([
        kpi("Accuracy", summary["accuracy"], decimals=1, suffix="%", scale=100, bar=summary["accuracy"], help="Share of correct predictions."),
        kpi("F1 (macro)", summary["f1_macro"], decimals=1, suffix="%", scale=100, bar=summary["f1_macro"], help="Mean F1 over classes (treats all classes equally)."),
        kpi("Precision", summary["precision_macro"], decimals=1, suffix="%", scale=100, bar=summary["precision_macro"], help="Macro-averaged precision."),
        kpi("Recall", summary["recall_macro"], decimals=1, suffix="%", scale=100, bar=summary["recall_macro"], help="Macro-averaged recall."),
        kpi("AUC (macro)", summary.get("auc_macro"), decimals=2, help="Mean one-vs-rest ROC AUC. Average precision: " + (f'{summary.get("ap_macro"):.3f}' if summary.get("ap_macro") == summary.get("ap_macro") else "—") + "."),
        kpi("Log-loss", summary.get("loss"), decimals=2, help="Cross-entropy on the evaluation set."),
    ])


def evaluation_panel(meta: ModelMeta, key: str = "ev") -> None:
    rep = report_for(meta)
    if rep is None:
        empty_state("This model has not been evaluated yet", "Open the Evaluation page and run the model on a labelled dataset to get the confusion matrix, ROC and PR curves.", "target")
        return
    s = meta.eval_summary or rep["summary"]
    ds = s.get("dataset")
    if ds:
        st.html(f'<div style="margin:.2rem 0 -.2rem"><span class="chip">dataset: {esc(str(ds))}</span><span class="chip">{rep["summary"]["n"]} samples</span></div>')
    eval_kpis(rep["summary"])
    t_cm, t_roc, t_pr, t_cls = st.tabs(["Confusion matrix", "ROC curve", "PR curve", "Per-class report"])
    names = rep["class_names"]
    with t_cm:
        norm = st.toggle("Normalise per actual class", False, key=f"{key}-norm")
        c1, c2 = st.columns([1.5, 1], gap="medium")
        with c1:
            plot(charts.confusion_fig(rep["confusion"], names, norm), f"{key}-cm-{norm}")
        with c2:
            cm = rep["confusion"].copy()
            np.fill_diagonal(cm, 0)
            idx = np.dstack(np.unravel_index(np.argsort(-cm.ravel()), cm.shape))[0][:8]
            rows = [(names[i], names[j], int(cm[i, j])) for i, j in idx if cm[i, j] > 0]
            st.html(side_title("Most frequent confusions"))
            if rows:
                st.dataframe(pd.DataFrame(rows, columns=["Actual", "Predicted as", "Count"]), hide_index=True, width="stretch")
            else:
                callout("No misclassified samples. 🎉")
    for tab, kind, fn in ((t_roc, "roc", charts.roc_fig), (t_pr, "pr", charts.pr_fig)):
        with tab:
            opts, default = _curve_options(rep, kind)
            sel = st.pills("Curves", opts, selection_mode="multi", default=default, key=f"{key}-{kind}-sel") or default
            curves = []
            for i, n in enumerate(sel):
                c = rep[kind][n]
                d = {"label": n if n in ("micro", "macro") else f"class {n}", "color": charts.color(i)}
                d.update({k: c[k] for k in (("fpr", "tpr", "auc") if kind == "roc" else ("precision", "recall", "ap"))})
                curves.append(d)
            plot(fn(curves), f"{key}-{kind}-{'-'.join(sel)}")
    with t_cls:
        df = rep["per_class"]
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            **{c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.3f") for c in ("Precision", "Recall", "F1")},
            "AUC": st.column_config.NumberColumn("AUC", format="%.3f"), "AP": st.column_config.NumberColumn("AP", format="%.3f")})
        st.download_button("Download report (CSV)", df.to_csv(index=False), f"{meta.name}-report.csv", "text/csv", icon=":material/download:", key=f"{key}-dl")
