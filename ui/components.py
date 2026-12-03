"""Reusable HTML building blocks (all user-supplied strings are escaped)."""
from __future__ import annotations

import base64
import getpass
import html
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import streamlit as st

from core.config import APP_NAME, APP_VERSION
from .charts import color

ASSETS = Path(__file__).resolve().parent.parent / "assets"
esc = html.escape

_I = 'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'
ICONS = {
    "cube": f'<svg {_I}><path d="M21 8 12 3 3 8v8l9 5 9-5z"/><path d="m3 8 9 5 9-5M12 13v8"/></svg>',
    "upload": f'<svg {_I}><path d="M12 16V4m0 0-4 4m4-4 4 4"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>',
    "image": f'<svg {_I}><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.6"/><path d="m21 16-5-5-8 8"/></svg>',
    "text": f'<svg {_I}><path d="M4 6h16M4 12h16M4 18h10"/></svg>',
    "chart": f'<svg {_I}><path d="M4 20V4"/><path d="M4 20h16"/><path d="m7 15 4-5 3 3 5-7"/></svg>',
    "chevron": f'<svg {_I}><path d="m9 6 6 6-6 6"/></svg>',
    "flask": f'<svg {_I}><path d="M9 3h6M10 3v6L4.5 19a1.5 1.5 0 0 0 1.3 2.2h12.4a1.5 1.5 0 0 0 1.3-2.2L14 9V3"/><path d="M7.5 15h9"/></svg>',
    "sparkle": f'<svg {_I}><path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M18 6l-2.5 2.5M8.5 15.5 6 18"/></svg>',
    "target": f'<svg {_I}><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/></svg>',
}
LOGO = (
    '<svg viewBox="0 0 32 32" fill="none"><path d="M16 3 4 9.5v13L16 29l12-6.5v-13z" stroke="#6cdda9" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M16 3v26M4 9.5l12 6.5 12-6.5" stroke="#6cdda9" stroke-width="1.6" stroke-linejoin="round" opacity=".55"/>'
    '<circle cx="16" cy="16" r="3" fill="#6cdda9"/></svg>'
)


def _img(svg: str, color: str = "#6cdda9") -> str:
    """st.html strips inline <svg>, so icons are embedded as base64 <img> (colour baked in)."""
    svg = svg.replace("currentColor", color).replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    data = base64.b64encode(svg.encode()).decode()
    return f'<img class="svgi" alt="" src="data:image/svg+xml;base64,{data}">'


def icon(name: str, color: str = "#6cdda9") -> str:
    return _img(ICONS[name], color) if name in ICONS else ""


@lru_cache(maxsize=1)
def _css() -> str:
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)  # drop comments
    return re.sub(r"\s+", " ", css).strip()           # one line: markdown must not see blank lines / indentation


def inject_theme() -> None:
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
def render_sidebar(pages: dict[str, Any]) -> None:
    try:
        user = getpass.getuser()
    except Exception:
        user = "user"
    with st.sidebar:
        st.html(f'<div class="brand"><div class="brand-logo">{_img(LOGO)}</div>'
                f'<div><div class="brand-name">{APP_NAME}</div><div class="brand-ver">v{APP_VERSION}</div></div></div>')
        for page in pages.values():
            st.page_link(page)
        with st.container(key="usercard"):
            st.html(f'<div class="usercard"><div class="avatar">{esc(user[:1].upper() or "U")}</div>'
                    f'<div><b>{esc(user)}</b><span>Local workspace</span></div></div>')


# ------------------------------------------------------------------ headers
def breadcrumbs(items: Sequence[str]) -> None:
    parts = []
    for i, it in enumerate(items):
        last = i == len(items) - 1
        parts.append(f"<b>{esc(it)}</b>" if last else f"<span>{esc(it)}</span>")
        if not last:
            parts.append(icon("chevron", "#8b8b92"))
    st.html(f'<div class="crumbs">{"".join(parts)}</div>')


def page_header(title: str, subtitle: str = "", badge: str = "", badge_kind: str = "") -> None:
    b = f'<span class="badge {badge_kind}"><span class="dot"></span>{esc(badge)}</span>' if badge else ""
    sub = f'<span class="page-sub">{esc(subtitle)}</span>' if subtitle else ""
    st.html(f'<div class="page-head"><h1 class="page-title">{esc(title)}</h1>{b}{sub}</div>')


def section(title: str) -> None:
    st.html(f'<div class="section-title">{esc(title)}</div>')


def badge(text: str, kind: str = "", dot: bool = True, live: bool = False) -> str:
    d = '<span class="dot"></span>' if dot else ""
    return f'<span class="badge {kind} {"live" if live else ""}">{d}{esc(text)}</span>'


def chips(items: Sequence[str], dim: bool = False, limit: int | None = None) -> str:
    items = list(items)
    shown = items[:limit] if limit else items
    out = "".join(f'<span class="chip {"dim" if dim else ""}">{esc(str(i))}</span>' for i in shown)
    if limit and len(items) > limit:
        out += f'<span class="chip dim">+{len(items) - limit}</span>'
    return out


def empty_state(title: str, text: str, icon_name: str = "cube") -> None:
    st.html(f'<div class="empty"><div class="ico">{icon(icon_name)}</div><h3>{esc(title)}</h3><p>{esc(text)}</p></div>')


def callout(text: str, warn: bool = False) -> None:
    st.html(f'<div class="callout {"warn" if warn else ""}">{esc(text)}</div>')


# ------------------------------------------------------------------ KPI cards
def fmt_num(v: float | None, decimals: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:,.{decimals}f}"


def human(n: float | None) -> str:
    if n is None:
        return "—"
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.1f}{unit}"
    return f"{n:.0f}"


def kpi(label: str, value: float | None = None, *, decimals: int = 0, suffix: str = "", scale: float = 1.0, text: str | None = None,
        help: str = "", bar: float | None = None, foot: str = "", extra_html: str = "") -> str:
    """One KPI card. ``value`` is animated (count-up) when decimals <= 2; pass ``text`` for a static value."""
    help_html = f'<span class="kpi-help" title="{esc(help)}">?</span>' if help else ""
    valid = value is not None and not (isinstance(value, float) and not math.isfinite(value))
    if text is not None:
        val_html = f'<div class="kpi-value">{esc(text)}{f"<small>{esc(suffix)}</small>" if suffix else ""}</div>'
    elif not valid:
        val_html = '<div class="kpi-value">—</div>'
    else:
        v = float(value) * scale
        decimals = min(decimals, 2)
        t = round(v * 10**decimals)
        small = f"<small>{esc(suffix)}</small>" if suffix else ""
        val_html = (f'<div class="kpi-value cu d{decimals}" style="--t:{t};--d:{10**decimals}">'
                    f'<span class="num"></span><span class="real">{v:,.{decimals}f}</span>{small}</div>')
    bar_html = f'<div class="bar"><i style="--w:{max(0, min(100, bar * 100)):.1f}%"></i></div>' if bar is not None and valid else ""
    foot_html = f'<div class="kpi-foot">{foot}</div>' if foot else ""
    return f'<div class="kpi"><div class="kpi-label">{esc(label)}{help_html}</div>{val_html}{bar_html}{extra_html}{foot_html}</div>'


def kpi_grid(cards: Sequence[str]) -> None:
    st.html(f'<div class="kpi-grid">{"".join(cards)}</div>')


# ------------------------------------------------------------------ predictions
def pred_rows(names: Sequence[str], probs: Sequence[float], *, threshold: float = 0.0, top_k: int = 5) -> str:
    order = sorted(range(len(probs)), key=lambda i: -probs[i])[:top_k]
    rows = []
    for rank, i in enumerate(order):
        off = " off" if probs[i] < threshold else ""
        top = " top" if rank == 0 and not off else ""
        rows.append(
            f'<div class="pred{off}{top}"><span class="dot" style="color:{color(i)}"></span>'
            f'<span class="name" title="{esc(str(names[i]))}">{esc(str(names[i]))}</span>'
            f'<span class="track"><i style="--w:{probs[i] * 100:.1f}%;--c:{color(i)}"></i></span>'
            f'<span class="pct">{probs[i] * 100:.1f}%</span></div>'
        )
    return "".join(rows)


def side_title(text: str, help: str = "") -> str:
    h = f'<span class="kpi-help" title="{esc(help)}">?</span>' if help else ""
    return f'<div class="side-title">{esc(text)}{h}</div>'
