import streamlit as st

from core import registry
from ui.components import empty_state, page_header
from ui.panels import playground_panel
from ui.state import model_picker

c1, c2 = st.columns([4, 1.6], vertical_alignment="center")
with c1:
    page_header("Playground", "Upload an image or type some text and see the model output directly.")
meta = model_picker("Model", container=c2)

if meta is None:
    empty_state("No models to try yet", "Register a model on the Models page (or load the demo data) and it will show up here.", "cube")
else:
    st.html('<div style="height:.4rem"></div>')
    playground_panel(meta, key="pg")
