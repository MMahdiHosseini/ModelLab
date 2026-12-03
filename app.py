"""ModelLab — entrypoint.   Run with:  streamlit run app.py"""
import streamlit as st

from core.config import APP_NAME, ensure_dirs
from ui.components import inject_theme, render_sidebar

st.set_page_config(page_title=APP_NAME, page_icon=":material/deployed_code:", layout="wide", initial_sidebar_state="expanded")
ensure_dirs()
inject_theme()

PAGES = {
    "models": st.Page("views/models.py", title="Models", icon=":material/deployed_code:", url_path="models", default=True),
    "playground": st.Page("views/playground.py", title="Playground", icon=":material/play_circle:", url_path="playground"),
    "experiments": st.Page("views/experiments.py", title="Experiments", icon=":material/science:", url_path="experiments"),
    "evaluation": st.Page("views/evaluation.py", title="Evaluation", icon=":material/target:", url_path="evaluation"),
    "compare": st.Page("views/compare.py", title="Compare", icon=":material/compare_arrows:", url_path="compare"),
    "tensorboard": st.Page("views/tensorboard.py", title="TensorBoard", icon=":material/monitoring:", url_path="tensorboard"),
    "docs": st.Page("views/docs.py", title="Documentation", icon=":material/menu_book:", url_path="docs"),
}
nav = st.navigation(list(PAGES.values()), position="hidden")
render_sidebar(PAGES)
nav.run()
