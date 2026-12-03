import time

import pandas as pd
import streamlit as st

from core import registry, tracking
from ui.components import badge, empty_state, esc, kpi, kpi_grid, page_header, section
from ui.panels import plot, training_charts
from ui.snippets import QUICKSTART_AUTOLOG, QUICKSTART_TRACKING


@st.dialog("Import a run from CSV", width="large")
def import_dialog() -> None:
    st.caption("One row per epoch. Columns such as epoch, train_loss, val_loss, val_acc, val_f1 … (an `epoch` column is optional).")
    name = st.text_input("Run name", placeholder="resnet18-baseline")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        st.dataframe(df.head(8), hide_index=True, width="stretch")
        if st.button("Import run", type="primary", disabled=not name.strip()):
            rid = tracking.import_run_from_csv(name.strip(), df)
            st.toast("Run imported", icon=":material/check_circle:")
            st.rerun()


@st.dialog("Log epochs from your own code", width="large")
def quickstart_dialog() -> None:
    st.markdown("**1 · Automatic: wrap your training with `fit()`**")
    st.code(QUICKSTART_AUTOLOG, language="python")
    st.markdown("**2 · Manual: log whatever you want, per epoch**")
    st.code(QUICKSTART_TRACKING, language="python")
    st.caption("Runs appear here live while training — switch on **Live** to auto-refresh. Everything is also written to TensorBoard.")


def _status_badge(status: str) -> str:
    kind = {"running": "ghost", "finished": "mute", "failed": "err", "stopped": "warn"}.get(status, "mute")
    return badge(status.capitalize(), kind, live=status == "running")


def _table(runs: list[dict]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows, dfs = [], {}
    for r in runs:
        df = tracking.load_metrics(r["id"])
        dfs[r["id"]] = df
        b = tracking.best_epoch(df)
        last = df.iloc[-1] if len(df) else {}
        end = r.get("finished_at") or r.get("updated_at") or time.time()
        rows.append({
            "Run": r["name"], "Status": {"running": "● running"}.get(r["status"], r["status"]),
            "Epochs": f'{len(df)}/{r.get("total_epochs") or "?"}',
            "Best val loss": b["value"] if b else None,
            "Val acc": last.get("val_acc") if len(df) else None, "Val F1": last.get("val_f1") if len(df) else None,
            "Duration (s)": max(0, end - r["created_at"]), "Started": time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created_at"])),
            "ID": r["id"],
        })
    return pd.DataFrame(rows), dfs


def body(live: bool) -> None:
    runs = tracking.list_runs()
    table, dfs = _table(runs)
    running = sum(1 for r in runs if r["status"] == "running")
    best_acc = pd.to_numeric(table["Val acc"], errors="coerce").max()
    best_loss = pd.to_numeric(table["Best val loss"], errors="coerce").min()
    kpi_grid([
        kpi("Runs", len(runs), help="Tracked experiment runs."),
        kpi("Running now", running, help="Runs that logged an epoch in the last 3 minutes.", foot="live ●" if running else "idle"),
        kpi("Best val accuracy", None if pd.isna(best_acc) else best_acc, decimals=1, suffix="%", scale=100, bar=None if pd.isna(best_acc) else best_acc),
        kpi("Lowest val loss", None if pd.isna(best_loss) else best_loss, decimals=2),
        kpi("Epochs logged", sum(len(d) for d in dfs.values())),
    ])

    section("Runs")
    ev = st.dataframe(
        table.drop(columns=["ID"]), hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row", key="runs_table",
        column_config={
            "Best val loss": st.column_config.NumberColumn(format="%.4f"),
            "Val acc": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
            "Val F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
            "Duration (s)": st.column_config.NumberColumn(format="%.0f"),
        })
    rows = list(ev.selection.rows) if ev and ev.selection else []
    chosen = [runs[i] for i in rows if i < len(runs)] or runs[:1]
    if not rows:
        st.caption("Showing the latest run — select one or more rows to compare runs.")

    section("Training curves")
    names = [r["name"] for r in chosen]
    series = {(f'{r["name"]} · {r["id"][-4:]}' if names.count(r["name"]) > 1 else r["name"]): dfs[r["id"]] for r in chosen}
    training_charts(series, "exp", live=live)

    section("Details")
    t_par, t_ep, t_man = st.tabs(["Parameters", "Epoch table", "Manage"])
    with t_par:
        keys = sorted({k for r in chosen for k in r["params"]})
        if keys:
            st.dataframe(pd.DataFrame({lbl: {k: str(r["params"].get(k, "—")) for k in keys} for lbl, r in zip(series, chosen)}), width="stretch")
        else:
            st.caption("No parameters were logged for this run.")
    with t_ep:
        pick = st.selectbox("Run", list(series), key="ep_pick") if len(series) > 1 else next(iter(series))
        df = series[pick]
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download CSV", df.to_csv(index=False), f"{pick}.csv", "text/csv", icon=":material/download:", key="ep_dl")
    with t_man:
        st.caption(f"Selected: {', '.join(series)}")
        models = {m.id: m for m in registry.list_models()}
        linked = [models[r["model_id"]].name for r in chosen if r.get("model_id") in models]
        if linked:
            st.html("".join(f'<span class="chip">model: {esc(n)}</span>' for n in linked))
        sure = st.checkbox("I understand that deleting a run also removes its TensorBoard logs", key="del_ok")
        if st.button("Delete selected run(s)", icon=":material/delete:", disabled=not sure, key="del_runs"):
            for r in chosen:
                tracking.delete_run(r["id"])
            st.session_state.pop("runs_table", None)
            st.rerun()


c1, c2, c3, c4 = st.columns([4, 1, 1.5, 1.6], vertical_alignment="center")
with c1:
    page_header("Experiments", "Loss, accuracy, F1 and training curves for every epoch.")
live = c2.toggle("Live", False, key="live_toggle", help="Refresh every 3 s while a model is training.")
if c3.button("Import CSV", icon=":material/upload_file:", width="stretch"):
    import_dialog()
if c4.button("Log from code", icon=":material/code:", width="stretch", type="primary"):
    quickstart_dialog()

if not tracking.list_runs():
    empty_state("No experiments yet", "Train with core.autolog.fit() or Run.log_epoch(), import a CSV, or load the demo data on the Models page.", "flask")
else:
    runner = st.fragment(run_every=3)(body) if live else st.fragment(body)
    runner(live)
