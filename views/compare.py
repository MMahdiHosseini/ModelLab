import numpy as np
import pandas as pd
import streamlit as st

from core import registry, tracking
from ui import charts
from ui.components import callout, empty_state, esc, page_header, section
from ui.panels import plot, training_charts
from ui.state import report_for

models = registry.list_models()
c1, c2 = st.columns([3, 3], vertical_alignment="center")
with c1:
    page_header("Compare", "Overlay several models in one chart: curves, ROC, PR and metrics.")
if not models:
    empty_state("Nothing to compare yet", "Register at least two models (or load the demo data on the Models page).", "chart")
    st.stop()

by_id = {m.id: m for m in models}
default = [i for i in st.session_state.get("compare_ids", []) if i in by_id]
if not default:
    ranked = sorted(models, key=lambda m: -(m.eval_summary or {}).get("accuracy", -1))
    default = [m.id for m in ranked[:3]]
sel = c2.multiselect("Models to compare", list(by_id), default=default, format_func=lambda i: by_id[i].name, max_selections=6, key="cmp_sel")
st.session_state["compare_ids"] = sel
chosen = [by_id[i] for i in sel]
if len(chosen) < 1:
    empty_state("Pick models", "Select two or more models above.", "chart")
    st.stop()
if len(chosen) == 1:
    st.html('<div class="callout">Select a second model to compare — showing a single model for now.</div>')

reports = {m.id: report_for(m) for m in chosen}
missing = [m.name for m in chosen if reports[m.id] is None]
if missing:
    st.html(f'<div class="callout warn" style="margin-top:.6rem">Not evaluated yet (skipped in ROC / PR / metrics): {esc(", ".join(missing))}. Run them on the Evaluation page.</div>')
evald = [m for m in chosen if reports[m.id] is not None]
color_of = {m.id: charts.color(i) for i, m in enumerate(chosen)}

t_over, t_curves, t_roc, t_pr, t_cm = st.tabs(["Overview", "Training curves", "ROC curves", "PR curves", "Confusion matrices"])

# ---------------------------------------------------------------- overview
with t_over:
    if not evald:
        empty_state("No evaluations to show", "Evaluate the selected models first.", "target")
    else:
        rows = {}
        for m in chosen:
            s = (reports[m.id] or {}).get("summary", {})
            rows[m.name] = {
                "Accuracy": s.get("accuracy"), "F1": s.get("f1_macro"), "Precision": s.get("precision_macro"), "Recall": s.get("recall_macro"),
                "AUC": s.get("auc_macro"), "AP": s.get("ap_macro"), "Log-loss": s.get("loss"),
                "Latency (ms)": m.latency_ms, "Params": m.num_params, "Size (KB)": (m.size_bytes or 0) / 1024 or None,
            }
        df = pd.DataFrame(rows).T.astype(float)
        up_cols, down_cols = ["Accuracy", "F1", "Precision", "Recall", "AUC", "AP"], ["Log-loss", "Latency (ms)", "Params", "Size (KB)"]
        styler = (df.style.format({"Accuracy": "{:.3f}", "F1": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "AUC": "{:.3f}", "AP": "{:.3f}",
                                   "Log-loss": "{:.3f}", "Latency (ms)": "{:.2f}", "Params": "{:,.0f}", "Size (KB)": "{:,.0f}"}, na_rep="—")
                  .highlight_max(subset=up_cols, props="color:#6cdda9;font-weight:700")
                  .highlight_min(subset=down_cols, props="color:#6cdda9;font-weight:700"))
        st.dataframe(styler, width="stretch")
        st.caption("Green = best value in the column.")
        q = df.loc[[m.name for m in evald], up_cols]
        a, b = st.columns([1.5, 1], gap="medium")
        with a:
            plot(charts.grouped_bar(q, up_cols, "Quality metrics"), "cmp-bars")
        with b:
            plot(charts.radar_fig(q, up_cols, "Profile"), "cmp-radar")
        lat = df["Latency (ms)"].dropna()
        par = df["Params"].dropna()
        a, b = st.columns(2, gap="medium")
        if len(lat):
            with a:
                plot(charts.hbar(list(lat.index), [float(v) for v in lat], "Latency per sample (ms) — lower is better", " ms", 2), "cmp-lat")
        if len(par):
            with b:
                plot(charts.hbar(list(par.index), [float(v) for v in par], "Parameters — fewer is lighter", "", 0), "cmp-par")

# ---------------------------------------------------------------- training curves
with t_curves:
    runs_by_id = {r["id"]: r for r in tracking.list_runs()}
    linked = [m for m in chosen if m.run_id in runs_by_id]
    extra_ids = st.multiselect("Add other experiment runs", [i for i in runs_by_id if i not in {m.run_id for m in linked}],
                               format_func=lambda i: f'{runs_by_id[i]["name"]} · {i[-4:]}', key="cmp_extra_runs")
    series: dict[str, pd.DataFrame] = {}
    for m in linked:
        series[m.name] = tracking.load_metrics(m.run_id)
    for i in extra_ids:
        series[f'{runs_by_id[i]["name"]} · {i[-4:]}'] = tracking.load_metrics(i)
    series = {k: v for k, v in series.items() if len(v)}
    if not series:
        empty_state("No training runs", "The selected models are not linked to an experiment run. Train them with core.autolog.fit() or link a run from the model page.", "chart")
    else:
        groups: dict[str, dict[str, str]] = {}
        for df in series.values():
            for g, splits in tracking.group_metrics(list(df.columns)).items():
                groups.setdefault(g, {}).update(splits)
        gsorted = sorted(groups, key=lambda g: (["loss", "acc", "accuracy", "f1"].index(g.lower()) if g.lower() in ["loss", "acc", "accuracy", "f1"] else 9, g))
        cc1, cc2 = st.columns([1, 2])
        metric = cc1.selectbox("Metric", gsorted, format_func=tracking.pretty_metric, key="cmp_metric")
        splits = list(groups[metric])
        want = cc2.pills("Show", splits, selection_mode="multi", default=[s for s in splits if s in ("val", "value", "valid", "validation")] or splits, key=f"cmp_splits_{metric}") or splits
        traces = []
        for ri, (label, df) in enumerate(series.items()):
            for sp in want:
                col = tracking.group_metrics(list(df.columns)).get(metric, {}).get(sp)
                if col and df[col].notna().any():
                    d = df[["epoch", col]].dropna()
                    traces.append(dict(name=f"{label} · {sp}" if len(want) > 1 else label, x=d["epoch"], y=d[col], color=charts.color(ri),
                                       dash={"train": "dot", "test": "dash"}.get(sp, "solid")))
        if traces:
            plot(charts.line_fig(traces, f"{tracking.pretty_metric(metric)} — all models", height=440), f"cmp-curve-{metric}-{'-'.join(want)}")
        with st.expander("All metrics (one chart each)"):
            training_charts(series, "cmpall")

# ---------------------------------------------------------------- ROC / PR
def curve_tab(kind: str) -> None:
    if not evald:
        empty_state("No evaluations to show", "Evaluate the selected models first.", "target")
        return
    common = set.intersection(*[set(reports[m.id]["class_names"]) for m in evald])
    options = ["micro", "macro"] + [c for c in evald[0].class_names if c in common]
    default = "micro"
    avg = st.segmented_control("Curve", options, default=default, key=f"cmp_{kind}_avg", help="micro / macro average, or a single class (one-vs-rest).") or default
    curves = []
    for m in evald:
        c = reports[m.id][kind].get(avg)
        if not c:
            continue
        d = {"label": m.name, "color": color_of[m.id]}
        d.update({k: c[k] for k in (("fpr", "tpr", "auc") if kind == "roc" else ("precision", "recall", "ap"))})
        curves.append(d)
    if not curves:
        st.warning("None of the selected models has this curve.")
        return
    title = f"{'ROC' if kind == 'roc' else 'Precision–Recall'} — {avg if avg in ('micro', 'macro') else 'class ' + avg}"
    plot((charts.roc_fig if kind == "roc" else charts.pr_fig)(curves, title, height=520), f"cmp-{kind}-{avg}")


with t_roc:
    curve_tab("roc")
with t_pr:
    curve_tab("pr")

# ---------------------------------------------------------------- confusion matrices
with t_cm:
    if not evald:
        empty_state("No evaluations to show", "Evaluate the selected models first.", "target")
    else:
        norm = st.toggle("Normalise per actual class", True, key="cmp_cm_norm")
        cols = st.columns(min(3, len(evald)), gap="medium")
        for i, m in enumerate(evald):
            with cols[i % len(cols)]:
                st.html(f'<div class="side-title" style="margin-top:.5rem">{esc(m.name)}</div>')
                rep = reports[m.id]
                plot(charts.confusion_fig(rep["confusion"], rep["class_names"], norm), f"cmp-cm-{m.id}-{norm}")
