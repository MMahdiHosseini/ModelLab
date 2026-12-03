"""Plotly figures styled for the dark/green theme."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PALETTE = ["#6cdda9", "#f4f4f5", "#2dd4bf", "#bef264", "#10b981", "#9ca3af", "#facc15", "#4ade80", "#67e8f9", "#a7f3d0"]
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
GRID = "#1c1c1f"
CONFIG = {"displaylogo": False, "displayModeBar": "hover", "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"], "responsive": True}


def color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _layout(height: int, title: str | None = None, **kw: Any) -> dict[str, Any]:
    axis = dict(gridcolor=GRID, zerolinecolor="#26262a", linecolor="#26262a", tickcolor="#26262a", automargin=True)
    base: dict[str, Any] = dict(
        height=height,
        margin=dict(l=24, r=18, t=58 if title else 30, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, Vazirmatn, sans-serif", color="#a1a1aa", size=12),
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=15, color="#f4f4f5")) if title else None,
        colorway=PALETTE,
        hoverlabel=dict(bgcolor="#09090b", bordercolor="#6cdda9", font=dict(color="#f4f4f5", family="DM Sans")),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=axis,
        yaxis=axis,
    )
    base.update(kw)
    return base


# ------------------------------------------------------------------ line charts
def line_fig(traces: Sequence[dict[str, Any]], title: str, *, y_title: str | None = None, x_title: str = "Epoch",
             height: int = 340, log_y: bool = False) -> go.Figure:
    fig = go.Figure()
    for i, t in enumerate(traces):
        n = len(t["x"])
        fig.add_trace(go.Scatter(
            x=t["x"], y=t["y"], name=t["name"], mode="lines+markers" if n <= 80 else "lines",
            line=dict(color=t.get("color", color(i)), width=t.get("width", 2.4), dash=t.get("dash", "solid"), shape="spline", smoothing=0.4),
            marker=dict(size=5, color=t.get("color", color(i))), legendgroup=t.get("group"), opacity=t.get("opacity", 1),
            hovertemplate="%{y:.4f}<extra>" + t["name"] + "</extra>", connectgaps=True,
        ))
    fig.update_layout(**_layout(height, title, hovermode="x unified"))
    fig.update_xaxes(title=dict(text=x_title, font=dict(size=11)), dtick=None)
    fig.update_yaxes(title=dict(text=y_title, font=dict(size=11)) if y_title else None, type="log" if log_y else "linear")
    return fig


# ------------------------------------------------------------------ confusion matrix
def confusion_fig(cm: np.ndarray, names: list[str], normalize: bool = False) -> go.Figure:
    cm = np.asarray(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True)) if normalize else cm.astype(float)
    k = len(names)
    zmax = float(z.max()) if z.size else 1.0
    fig = go.Figure(go.Heatmap(
        z=z, x=names, y=names, xgap=3, ygap=3, showscale=False,
        colorscale=[[0, "#0e0e10"], [0.01, "#10261d"], [0.5, "#1f7a57"], [1, "#6cdda9"]],
        customdata=cm, hovertemplate="Actual <b>%{y}</b><br>Predicted <b>%{x}</b><br>Count: %{customdata}<extra></extra>",
    ))
    if k <= 20:
        for i in range(k):
            for j in range(k):
                v = z[i, j]
                label = (f"{v:.0%}" if normalize else f"{int(cm[i, j])}")
                fig.add_annotation(x=names[j], y=names[i], text=label if (cm[i, j] or i == j) else "", showarrow=False,
                                   font=dict(size=12 if k <= 12 else 10, color="#04130c" if v > 0.55 * zmax else "#d4d4d8"))
    size = int(min(760, max(380, 46 * k + 150)))
    fig.update_layout(**_layout(size, None))
    fig.update_xaxes(title="Predicted", side="bottom", showgrid=False, type="category")
    fig.update_yaxes(title="Actual", autorange="reversed", showgrid=False, type="category")
    return fig


# ------------------------------------------------------------------ ROC / PR
def roc_fig(curves: Sequence[dict[str, Any]], title: str = "ROC curve", height: int = 480) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#3a3a3f", dash="dot", width=1.4), name="Chance", hoverinfo="skip"))
    for i, c in enumerate(curves):
        fig.add_trace(go.Scatter(
            x=c["fpr"], y=c["tpr"], mode="lines", name=f"{c['label']}  (AUC {c['auc']:.3f})",
            line=dict(color=c.get("color", color(i)), width=2.6, dash=c.get("dash", "solid")),
            fill="tozeroy" if len(curves) == 1 else None, fillcolor="rgba(108,221,169,.08)",
            hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra>" + c["label"] + "</extra>",
        ))
    fig.update_layout(**_layout(height, title, hovermode="closest"))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
    return fig


def pr_fig(curves: Sequence[dict[str, Any]], title: str = "Precision-Recall curve", height: int = 480) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(curves):
        fig.add_trace(go.Scatter(
            x=c["recall"], y=c["precision"], mode="lines", name=f"{c['label']}  (AP {c['ap']:.3f})",
            line=dict(color=c.get("color", color(i)), width=2.6, dash=c.get("dash", "solid")),
            fill="tozeroy" if len(curves) == 1 else None, fillcolor="rgba(108,221,169,.08)",
            hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra>" + c["label"] + "</extra>",
        ))
    fig.update_layout(**_layout(height, title, hovermode="closest"))
    fig.update_xaxes(title="Recall", range=[0, 1])
    fig.update_yaxes(title="Precision", range=[0, 1.02])
    return fig


# ------------------------------------------------------------------ comparison charts
def grouped_bar(df: pd.DataFrame, metrics: list[str], title: str = "Metrics", height: int = 380) -> go.Figure:
    """df: index = model name, columns include ``metrics`` (values 0..1)."""
    fig = go.Figure()
    for i, (name, row) in enumerate(df.iterrows()):
        fig.add_trace(go.Bar(
            x=metrics, y=[row.get(m) for m in metrics], name=str(name), marker=dict(color=color(i), line=dict(width=0)),
            text=[f"{row.get(m):.3f}" if pd.notna(row.get(m)) else "" for m in metrics], textposition="outside", textfont=dict(size=10, color="#a1a1aa"),
            hovertemplate="%{x}: %{y:.4f}<extra>" + str(name) + "</extra>",
        ))
    fig.update_layout(**_layout(height, title, barmode="group", bargap=0.22, bargroupgap=0.06))
    fig.update_yaxes(range=[0, 1.12])
    return fig


def radar_fig(df: pd.DataFrame, metrics: list[str], title: str = "Profile", height: int = 380) -> go.Figure:
    fig = go.Figure()
    for i, (name, row) in enumerate(df.iterrows()):
        vals = [row.get(m) if pd.notna(row.get(m)) else 0 for m in metrics]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=metrics + metrics[:1], name=str(name), fill="toself", opacity=0.9,
                                      line=dict(color=color(i), width=2.2), fillcolor=_rgba(color(i), 0.12)))
    fig.update_layout(**_layout(height, title), polar=dict(bgcolor="rgba(0,0,0,0)",
                      radialaxis=dict(range=[max(0, float(np.nanmin(df[metrics].to_numpy(dtype=float))) - 0.1), 1], gridcolor=GRID, linecolor=GRID, showticklabels=False),
                      angularaxis=dict(gridcolor=GRID, linecolor=GRID)))
    return fig


def hbar(labels: list[str], values: list[float], title: str, unit: str = "", decimals: int = 2, height: int = 300) -> go.Figure:
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=[color(i) for i in range(len(labels))]),
                           text=[f"{v:,.{decimals}f}{unit}" for v in values], textposition="outside", textfont=dict(color="#a1a1aa", size=11),
                           hovertemplate="%{y}: %{x:,.3f}" + unit + "<extra></extra>"))
    fig.update_layout(**_layout(height, title, showlegend=False, bargap=0.35))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, max(values) * 1.25 if values else 1])
    return fig


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"
