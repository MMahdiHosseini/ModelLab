import json

import streamlit as st

from core import registry, tracking
from ui.components import badge, breadcrumbs, chips, empty_state, esc, fmt_num, human, icon, kpi, kpi_grid, page_header, section
from ui.dialogs import code_dialog, delete_dialog, demo_dialog, upload_model_dialog
from ui.panels import evaluation_panel, playground_panel, training_panel
from ui.state import runner_for


def _open(model_id: str) -> None:
    st.session_state["open_model"] = model_id
    st.session_state["model_id"] = model_id


def _close() -> None:
    st.session_state.pop("open_model", None)


# ------------------------------------------------------------------ gallery
def gallery() -> None:
    models = registry.list_models()
    c1, c2, c3 = st.columns([5, 1.5, 1.4], vertical_alignment="center")
    with c1:
        page_header("Models", "Upload trained models, try them out and evaluate them.")
    if c2.button("Upload model", type="primary", icon=":material/upload:", width="stretch"):
        upload_model_dialog()
    if c3.button("Demo data", icon=":material/auto_awesome:", width="stretch"):
        demo_dialog()
    st.html('<div style="height:.6rem"></div>')

    if not models:
        empty_state("No models yet", "Upload your trained PyTorch / ONNX model, or load the demo data to explore the platform right away.", "cube")
        return

    kpi_grid([
        kpi("Models", len(models), help="Registered models."),
        kpi("Evaluated", sum(1 for m in models if m.eval_summary), help="Models with a saved evaluation."),
        kpi("Experiment runs", len(tracking.list_runs()), help="Runs tracked in the experiment tracker."),
        kpi("Best accuracy", max((m.eval_summary["accuracy"] for m in models if m.eval_summary), default=None), decimals=1, suffix="%", scale=100,
            help="Highest accuracy among evaluated models."),
    ])
    section("Your models")
    cols = st.columns(3, gap="medium")
    for i, m in enumerate(models):
        with cols[i % 3]:
            with st.container(key=f"mc-{m.id}"):
                s = m.eval_summary or {}
                ico = icon("image" if m.task == "image-classification" else "text")
                st.html(
                    f'<div class="mc-top"><div class="mc-ico">{ico}</div>{badge("Ready", "", True)}</div>'
                    f'<div class="mc-name">{esc(m.name)}</div>'
                    f'<div class="mc-desc">{esc(m.description) or esc(m.task.replace("-", " ").capitalize())}</div>'
                    f'<div style="margin-top:.55rem">{chips([m.backend, m.task.split("-")[0]], dim=True)}</div>'
                    f'<div class="mc-stats"><div><b>{fmt_num(s["accuracy"] * 100, 1) + "%" if s else "—"}</b><span>Accuracy</span></div>'
                    f'<div><b>{m.num_classes}</b><span>Classes</span></div>'
                    f'<div><b>{fmt_num(m.latency_ms, 1) + " ms" if m.latency_ms else "—"}</b><span>Latency</span></div></div>'
                )
                st.button("Open model", key=f"open-{m.id}", width="stretch", on_click=_open, args=(m.id,))


# ------------------------------------------------------------------ detail
def detail(meta: registry.ModelMeta) -> None:
    st.button("All models", icon=":material/arrow_back:", on_click=_close, key="back")
    breadcrumbs(["Models", meta.name])
    h, b1, b2, b3 = st.columns([6, 1.3, 2.2, .6], vertical_alignment="center")
    with h:
        st.html(f'<div class="page-head"><h1 class="page-title">{esc(meta.name)}</h1>{badge("Ready")}'
                f'<span class="page-sub">Everything is ready to be used</span></div>')
    if b1.button("Compare", type="tertiary", icon=":material/compare_arrows:", width="stretch"):
        ids = st.session_state.get("compare_ids", [])
        st.session_state["compare_ids"] = list(dict.fromkeys([meta.id] + ids))[:4]
        st.switch_page("views/compare.py")
    if b2.button("Copy code to use it", icon=":material/content_copy:", width="stretch"):
        code_dialog(meta)
    with b3.popover("", icon=":material/more_vert:", width="stretch"):
        if st.button("Run speed benchmark", icon=":material/speed:", width="stretch", key="bench"):
            with st.spinner("Benchmarking…"):
                ms = runner_for(meta).benchmark()
                registry.update_meta(meta.id, latency_ms=ms)
            st.rerun()
        st.download_button("Download weights", meta.weights_path.read_bytes(), meta.weights_file, icon=":material/download:", width="stretch", key="dlw")
        runs = tracking.list_runs()
        ids = [None] + [r["id"] for r in runs]
        cur = ids.index(meta.run_id) if meta.run_id in ids else 0
        pick = st.selectbox("Linked run", ids, index=cur, format_func=lambda i: "— none —" if i is None else next(r["name"] for r in runs if r["id"] == i), key="linkrun")
        if pick != meta.run_id:
            registry.update_meta(meta.id, run_id=pick)
            st.rerun()
        if st.button("Delete model", icon=":material/delete:", width="stretch", key="del"):
            delete_dialog(meta)

    s = meta.eval_summary or {}
    fps = 1000.0 / meta.latency_ms if meta.latency_ms else None
    kpi_grid([
        kpi("Loss", s.get("loss"), decimals=2, help="Log-loss on the saved evaluation.", foot="" if s else "not evaluated"),
        kpi("Accuracy", s.get("accuracy"), decimals=1, suffix="%", scale=100, bar=s.get("accuracy"), help="Share of correct predictions on the evaluation set."),
        kpi("Inference speed", None if (fps and fps >= 10000) else fps, text=human(fps) if (fps and fps >= 10000) else None, decimals=0, suffix=" fps", help="Single-sample CPU throughput.", foot=f"{meta.latency_ms:.2f} ms / sample" if fps else "run the benchmark (⋮ menu)"),
        kpi("Classes", meta.num_classes, help="Number of output classes.", extra_html=f'<div style="margin-top:.55rem">{chips(meta.class_names, dim=True, limit=3)}</div>'),
        kpi("Parameters", text=human(meta.num_params), help="Number of trainable parameters.", foot=f"{(meta.size_bytes or 0) / 1024:.0f} KB on disk"),
    ])

    section("Try model")
    t_try, t_train, t_eval, t_info = st.tabs(["Playground", "Training", "Evaluation", "Details"])
    with t_try:
        playground_panel(meta, key="detail-pg")
    with t_train:
        training_panel(meta, key="detail-tr")
    with t_eval:
        evaluation_panel(meta, key="detail-ev")
    with t_info:
        d = {k: v for k, v in meta.__dict__.items() if k not in ("eval_summary",)}
        st.json(d)


def render() -> None:
    meta = registry.get_model(st.session_state.get("open_model"))
    if meta:
        detail(meta)
    else:
        gallery()


render()
