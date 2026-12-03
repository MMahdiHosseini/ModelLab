"""Cached resources shared by the pages."""
from __future__ import annotations

from typing import Any

import streamlit as st

from core import registry
from core.inference import ModelRunner
from core.metrics import compute_report


@st.cache_resource(show_spinner=False, max_entries=6)
def get_runner(model_id: str, stamp: float) -> ModelRunner:
    meta = registry.get_model(model_id)
    if meta is None:
        raise FileNotFoundError(model_id)
    return ModelRunner(meta)


def runner_for(meta: registry.ModelMeta) -> ModelRunner:
    stamp = meta.weights_path.stat().st_mtime if meta.weights_path.exists() else 0.0
    return get_runner(meta.id, stamp)


@st.cache_data(show_spinner=False, max_entries=32)
def _report(model_id: str, stamp: float, class_names: tuple[str, ...]) -> dict[str, Any] | None:
    ev = registry.load_eval(model_id)
    if ev is None:
        return None
    return compute_report(ev[0], ev[1], list(class_names))


def report_for(meta: registry.ModelMeta) -> dict[str, Any] | None:
    return _report(meta.id, registry.eval_stamp(meta.id), tuple(meta.class_names))


def model_picker(label: str = "Model", key: str = "model_id", container=None, *, only_evaluated: bool = False):
    """Selectbox over registered models, synchronised through st.session_state[key]."""
    models = registry.list_models()
    if only_evaluated:
        models = [m for m in models if registry.eval_stamp(m.id)]
    if not models:
        return None
    ids = [m.id for m in models]
    cur = st.session_state.get(key)
    index = ids.index(cur) if cur in ids else 0
    target = container or st
    chosen = target.selectbox(label, ids, index=index, format_func=lambda i: next(m.name for m in models if m.id == i), key=f"{key}_picker")
    st.session_state[key] = chosen
    return next(m for m in models if m.id == chosen)
