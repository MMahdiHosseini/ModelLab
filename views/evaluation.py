import io

import pandas as pd
import streamlit as st

from core import dataset, registry
from core.metrics import compute_report, predictions_to_arrays
from ui.components import callout, empty_state, esc, page_header
from ui.panels import evaluation_panel
from ui.state import model_picker, runner_for


def _finish(meta, y_true, probs, dataset_name: str) -> None:
    rep = compute_report(y_true, probs, meta.class_names)
    registry.save_eval(meta.id, y_true, probs, {**rep["summary"], "dataset": dataset_name})
    st.toast(f"Evaluation saved — accuracy {rep['summary']['accuracy']:.1%}", icon=":material/check_circle:")
    st.rerun()


def run_form(meta) -> None:
    src = st.segmented_control("Source", ["Run the model on a dataset", "Upload predictions file"], default="Run the model on a dataset", key="ev_src")
    if src == "Upload predictions file":
        st.caption("CSV with a label column (class name or index) and one probability column per class, named `prob_<class>` or `<class>`.")
        up = st.file_uploader("Predictions CSV", type=["csv"], key="ev_pred")
        if up is None:
            return
        df = pd.read_csv(up)
        label_col = st.selectbox("Label column", list(df.columns), key="ev_label_p")
        if st.button("Compute metrics", type="primary", key="ev_go_p"):
            try:
                y, p, _ = predictions_to_arrays(df, label_col, meta.class_names)
                _finish(meta, y, p, up.name)
            except Exception as e:
                st.error(str(e))
        return

    if meta.task == "image-classification":
        st.caption("A **.zip** with one folder per class, the folder name must equal the class name:  `cat/1.png, dog/7.jpg …`")
        up = st.file_uploader("Image dataset (.zip)", type=["zip"], key="ev_zip")
        mx = st.number_input("Max. images", 10, 20000, 3000, step=500, key="ev_max")
        if up is not None and st.button("Evaluate", type="primary", icon=":material/play_arrow:", key="ev_go_i"):
            try:
                with st.spinner("Reading images…"):
                    imgs, y, info = dataset.read_image_zip(io.BytesIO(up.getvalue()), meta.class_names, int(mx))
                bar = st.progress(0.0, f"Running the model on {len(imgs)} images…")
                probs = runner_for(meta).predict_many(imgs, progress=lambda p: bar.progress(p, f"Running the model on {len(imgs)} images…"))
                if info["unknown_folders"]:
                    st.toast(f"Ignored folders not in the class list: {', '.join(list(info['unknown_folders'])[:4])}", icon=":material/info:")
                _finish(meta, y, probs, up.name)
            except Exception as e:
                st.error(str(e))
    else:
        st.caption("A **CSV** with a text column and a label column (class name or class index).")
        up = st.file_uploader("Text dataset (.csv)", type=["csv"], key="ev_csv")
        if up is None:
            return
        df = pd.read_csv(up)
        c1, c2 = st.columns(2)
        text_col = c1.selectbox("Text column", list(df.columns), index=0, key="ev_tcol")
        label_col = c2.selectbox("Label column", list(df.columns), index=min(1, len(df.columns) - 1), key="ev_lcol")
        if st.button("Evaluate", type="primary", icon=":material/play_arrow:", key="ev_go_t"):
            try:
                texts, y, _ = dataset.read_text_csv(df, text_col, label_col, meta.class_names)
                bar = st.progress(0.0, f"Running the model on {len(texts)} texts…")
                probs = runner_for(meta).predict_many(texts, progress=lambda p: bar.progress(p, "Running the model…"))
                _finish(meta, y, probs, up.name)
            except Exception as e:
                st.error(str(e))


c1, c2 = st.columns([4, 1.6], vertical_alignment="center")
with c1:
    page_header("Evaluation", "Confusion matrix, ROC and PR curves for a labelled dataset.")
meta = model_picker("Model", container=c2)

if meta is None:
    empty_state("No models to evaluate", "Register a model on the Models page (or load the demo data) first.", "target")
else:
    st.html('<div style="height:.4rem"></div>')
    with st.expander("Run a new evaluation", expanded=not meta.eval_summary, icon=":material/play_circle:"):
        run_form(meta)
    evaluation_panel(meta, key="ev")
