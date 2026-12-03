"""Modal dialogs: upload model, usage code, delete confirmation, demo loader."""
from __future__ import annotations

import json
import shutil
from typing import Any

import streamlit as st

from core import demo, registry, tracking
from core.config import BACKENDS, TASKS
from core.inference import ModelRunner
from core.registry import ModelMeta
from .snippets import EXPORT_TORCHSCRIPT, usage_code


def _floats(text: str, n_default: int, default: float) -> list[float]:
    try:
        vals = [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"'{text}' is not a list of numbers (use commas).")
    return vals or [default] * n_default


def _class_names(text: str) -> list[str]:
    parts = [p.strip() for p in text.replace(",", "\n").splitlines()]
    return [p for p in parts if p]


@st.dialog("Upload a trained model", width="large")
def upload_model_dialog() -> None:
    st.caption("Supported formats: TorchScript, ONNX, or a PyTorch state_dict together with a model_def.py that defines build_model().")
    c1, c2 = st.columns(2)
    task = c1.selectbox("Task", list(TASKS), format_func=TASKS.get, key="up_task")
    backend = c2.selectbox("Format", list(BACKENDS), format_func=BACKENDS.get, key="up_backend")
    if backend == "pytorch":
        st.warning("model_def.py is executed on this machine. Only upload code you trust.", icon=":material/warning:")

    with st.form("upload_form", border=False):
        name = st.text_input("Model name", placeholder="e.g. fish-model-001")
        desc = st.text_input("Description (optional)")
        c1, c2 = st.columns(2)
        ext = {"torchscript": ["pt", "pth", "torchscript", "ts"], "onnx": ["onnx"], "pytorch": ["pt", "pth", "ckpt"]}[backend]
        weights = c1.file_uploader("Weights file", type=ext, key="up_weights")
        model_def = c2.file_uploader(
            "model_def.py" + (" (required)" if backend == "pytorch" else " (optional hooks)"), type=["py"], key="up_def",
            help="Defines build_model(). May also define preprocess_image(img) / preprocess_text(text) to replace the default pre-processing.")
        classes = st.text_area("Class names (one per line or comma separated)", height=100, placeholder="cat\ndog\nbird")
        out_type = st.selectbox("Model output", ["auto", "logits", "probabilities"], help="auto: detected from the values. Binary models with a single output are supported.")

        if task == "image-classification":
            st.markdown("**Image pre-processing**")
            c1, c2, c3 = st.columns(3)
            h = c1.number_input("Input height", 1, 4096, 224)
            w = c2.number_input("Input width", 1, 4096, 224)
            ch = c3.selectbox("Channels", [3, 1], format_func=lambda c: "RGB (3)" if c == 3 else "Grayscale (1)")
            c1, c2, c3 = st.columns([2, 2, 1.4])
            mean = c1.text_input("Mean (per channel)", "0.485, 0.456, 0.406")
            std = c2.text_input("Std (per channel)", "0.229, 0.224, 0.225")
            scale = c3.checkbox("Scale to 0–1", True)
            vocab, max_len, lower, pad_id, unk_id = None, 128, True, 0, 1
        else:
            st.markdown("**Text pre-processing**")
            vocab = st.file_uploader("vocab.json (token → id)", type=["json"], key="up_vocab")
            c1, c2, c3, c4 = st.columns(4)
            max_len = c1.number_input("Max length", 1, 8192, 128)
            pad_id = c2.number_input("PAD id", 0, 10**7, 0)
            unk_id = c3.number_input("UNK id", 0, 10**7, 1)
            lower = c4.checkbox("Lowercase", True)
            h = w = 224; ch = 3; mean = std = ""; scale = True

        runs = tracking.list_runs()
        run_id = st.selectbox("Link an experiment run (optional)", [None] + [r["id"] for r in runs],
                              format_func=lambda i: "— none —" if i is None else next(r["name"] + "  ·  " + r["id"] for r in runs if r["id"] == i))
        submitted = st.form_submit_button("Register model", type="primary", width="stretch")

    with st.expander("How do I export my model?"):
        st.code(EXPORT_TORCHSCRIPT, language="python")

    if not submitted:
        return
    try:
        names = _class_names(classes)
        if not name.strip():
            raise ValueError("Please enter a model name.")
        if weights is None:
            raise ValueError("Please upload the weights file.")
        if len(names) < 2:
            raise ValueError("Enter at least two class names.")
        if backend == "pytorch" and model_def is None:
            raise ValueError("A state_dict model needs model_def.py.")
        if task == "text-classification" and vocab is None:
            raise ValueError("Text models need a vocab.json (or a preprocess_text hook in model_def.py — then upload any small vocab file such as {}).")
        mid = registry.new_model_id(name)
        kw: dict[str, Any] = {}
        if task == "image-classification":
            kw = dict(input_size=[int(h), int(w)], channels=int(ch), scale_255=bool(scale),
                      mean=_floats(mean, ch, 0.0), std=_floats(std, ch, 1.0))
            if len(kw["mean"]) not in (1, ch) or len(kw["std"]) not in (1, ch):
                raise ValueError(f"Mean/std need 1 or {ch} values.")
        else:
            json.loads(vocab.getvalue())  # validate
            kw = dict(max_len=int(max_len), pad_id=int(pad_id), unk_id=int(unk_id), lowercase=bool(lower))
        wname = "weights" + ("." + weights.name.rsplit(".", 1)[-1] if "." in weights.name else ".pt")
        meta = ModelMeta(id=mid, name=name.strip(), task=task, backend=backend, weights_file=wname, class_names=names,
                         description=desc.strip(), output_type=out_type, run_id=run_id, **kw)
        registry.register_model(meta, weights.getvalue(), vocab=vocab.getvalue() if vocab else None,
                                model_def=model_def.getvalue() if model_def else None)
    except Exception as e:
        st.error(str(e))
        return

    with st.spinner("Validating the model with a test inference…"):
        try:
            runner = ModelRunner(meta)
            meta.latency_ms = runner.benchmark(n=15, warmup=3)
            dummy_probs = runner.predict_batch(_dummy(meta))
            if dummy_probs.shape[1] != len(names):
                raise ValueError(f"The model outputs {dummy_probs.shape[1]} classes but you listed {len(names)} class names.")
            if meta.task == "image-classification":
                import numpy as np  # noqa
            meta.num_params = _count_params(runner)
            registry.save_meta(meta)
        except Exception as e:
            registry.delete_model(mid)
            st.error(f"The model could not be run: {e}")
            return
    st.session_state["open_model"] = mid
    st.session_state["model_id"] = mid
    st.toast(f"“{meta.name}” is ready", icon=":material/check_circle:")
    st.rerun()


def _dummy(meta: ModelMeta):
    import numpy as np

    if meta.task == "image-classification":
        return np.random.rand(1, meta.channels, int(meta.input_size[0]), int(meta.input_size[1])).astype("float32")
    return np.ones((1, meta.max_len), dtype="int64")


def _count_params(runner: ModelRunner) -> int | None:
    m = getattr(runner.backend, "model", None)
    try:
        return int(sum(p.numel() for p in m.parameters()))
    except Exception:
        return None


@st.dialog("Copy code to use it", width="large")
def code_dialog(meta: ModelMeta) -> None:
    st.caption("Download the weights from the ⋮ menu, then use this snippet to run the model anywhere.")
    st.code(usage_code(meta), language="python")


@st.dialog("Delete model")
def delete_dialog(meta: ModelMeta) -> None:
    st.write(f"Delete **{meta.name}** and its saved evaluation? This cannot be undone.")
    also_run = st.checkbox("Also delete the linked experiment run", False) if meta.run_id else False
    c1, c2 = st.columns(2)
    if c1.button("Cancel", width="stretch"):
        st.rerun()
    if c2.button("Delete", type="primary", width="stretch"):
        registry.delete_model(meta.id)
        if also_run and meta.run_id:
            tracking.delete_run(meta.run_id)
        st.session_state.pop("open_model", None)
        st.session_state.pop("model_id", None)
        st.toast("Model deleted", icon=":material/delete:")
        st.rerun()


@st.dialog("Load demo data", width="large")
def demo_dialog() -> None:
    st.write("Trains **4 small models** (3 digit classifiers + 1 sentiment classifier) and a few experiment runs "
             "on bundled data, using the same auto-logging you will use for your own models. Takes ~20 s on CPU.")
    if st.button("Train demo models", type="primary", icon=":material/play_arrow:"):
        bar = st.progress(0.0, "Starting…")
        try:
            ids = demo.seed_demo(lambda p, m: bar.progress(min(p, 1.0), m))
        except Exception as e:
            st.error(f"Demo training failed: {e}")
            return
        st.session_state["model_id"] = ids[0]
        st.session_state["compare_ids"] = ids[:3]
        st.toast("Demo data is ready", icon=":material/check_circle:")
        st.rerun()
    st.divider()
    st.caption("Sample evaluation files for the demo models:")
    c1, c2 = st.columns(2)
    c1.download_button("digits_eval.zip", demo.digits_zip_bytes(), "digits_eval.zip", "application/zip", icon=":material/folder_zip:", width="stretch")
    c2.download_button("sentiment_eval.csv", demo.sentiment_csv_bytes(), "sentiment_eval.csv", "text/csv", icon=":material/table:", width="stretch")
