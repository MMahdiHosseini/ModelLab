import pandas as pd
import streamlit as st

from core import tensorboard_utils as tb
from core.config import TB_DIR, TB_HOST, TB_PORT, TB_PUBLIC_URL
from ui import charts
from ui.components import badge, callout, empty_state, esc, page_header
from ui.panels import plot

running = tb.is_port_open()
c1, c2, c3 = st.columns([5, 1.4, 1.4], vertical_alignment="center")
with c1:
    page_header("TensorBoard", "Training curves from every run, embedded live.", "Running" if running else "Stopped", "" if running else "mute")
if not running:
    if c2.button("Start server", type="primary", icon=":material/play_arrow:", width="stretch"):
        with st.spinner("Starting TensorBoard…"):
            ok, msg = tb.start()
        if ok:
            st.toast(msg, icon=":material/check_circle:")
        else:
            st.error(msg)
        st.rerun()
else:
    c2.link_button("Open in tab", TB_PUBLIC_URL, icon=":material/open_in_new:", width="stretch")
    if c3.button("Stop", icon=":material/stop:", width="stretch"):
        tb.stop()
        st.rerun()

t_embed, t_native = st.tabs(["TensorBoard", "Training curves (built-in viewer)"])

with t_embed:
    if running:
        if hasattr(st, "iframe"):
            st.iframe(TB_PUBLIC_URL, height=820)
        else:
            st.components.v1.iframe(TB_PUBLIC_URL, height=820)
        st.caption(f"Serving `{TB_DIR}` on port {TB_PORT}. Deployed on a server? Set MODELLAB_TB_URL to the public address of TensorBoard.")
    else:
        empty_state("TensorBoard is not running", "Press “Start server” to launch it on the log folder of this platform. Every run you track is written there automatically.", "chart")
        st.code(f"tensorboard --logdir {TB_DIR} --port {TB_PORT}", language="bash")

with t_native:
    df = tb.read_scalars()
    if df.empty:
        empty_state("No TensorBoard event files yet", "Train a model with core.autolog.fit() / Run.log_epoch() and the curves appear here.", "chart")
    else:
        tags = sorted(df["tag"].unique())
        runs = sorted(df["run"].unique())
        a, b = st.columns([1, 2])
        tag = a.selectbox("Scalar", tags, key="tb_tag")
        sel = b.multiselect("Runs", runs, default=runs[:4], key="tb_runs")
        smooth = st.slider("Smoothing", 0.0, 0.95, 0.0, 0.05, key="tb_smooth")
        traces = []
        for i, r in enumerate(sel):
            d = df[(df["run"] == r) & (df["tag"] == tag)].sort_values("step")
            if d.empty:
                continue
            y = d["value"].ewm(alpha=1 - smooth).mean() if smooth else d["value"]
            traces.append(dict(name=r, x=d["step"], y=y, color=charts.color(i)))
        if traces:
            plot(charts.line_fig(traces, tag, x_title="Step (epoch)", height=460), f"tb-{tag}-{'-'.join(sel)}-{smooth}")
