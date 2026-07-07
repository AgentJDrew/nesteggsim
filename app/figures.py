"""Plotly figure builders for the nesteggsim dashboard.

This module is deliberately independent of Streamlit: every function takes
plain nesteggsim result objects / numpy arrays and returns a
``plotly.graph_objects.Figure``. That keeps the visuals fully unit-testable
without a Streamlit runtime (see ``tests/test_dashboard.py``) and keeps the
app file (``app/dashboard.py``) focused on layout and widgets.

Design language (matches ``.streamlit/config.toml``):
- Transparent chart backgrounds so figures sit flush on the dark canvas.
- ``plotly_dark`` base, then chart-junk stripped: thin translucent gridlines,
  greyed axis titles, compact title font, unified hover, clean ``$`` ticks.
- A single cohesive, colorblind-friendly palette built around emerald.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from nesteggsim.metrics import SimulationResult
from nesteggsim.sequence_risk import SequenceComparisonResult
from nesteggsim.simulate import SimulationConfig, _SimulationOutput

__all__ = [
    "ACCENT",
    "wealth_fan_chart",
    "success_gauge",
    "terminal_histogram",
    "sequence_comparison_chart",
]

# --- palette -----------------------------------------------------------------
ACCENT = "#10b981"          # emerald -- primary accent
ACCENT_LIGHT = "#34d399"    # lighter emerald for the median line
AMBER = "#f59e0b"           # colorblind-safe contrast (crash-first / warnings)
SLATE = "#94a3b8"           # greyed labels / secondary text
GRID = "rgba(148, 163, 184, 0.14)"   # thin translucent gridlines
TRANSPARENT = "rgba(0, 0, 0, 0)"

# Translucent emerald shades for the fan bands (outer -> inner = fainter ->
# stronger), so the layered percentile bands read as depth around the median.
_BAND_FILL_OUTER = "rgba(16, 185, 129, 0.12)"   # 10-90 band
_BAND_FILL_INNER = "rgba(16, 185, 129, 0.22)"   # 25-75 band


def _apply_base_layout(fig: go.Figure, *, title: str, height: int = 420) -> go.Figure:
    """Apply the shared dark, chart-junk-stripped layout to a figure."""
    fig.update_layout(
        template="plotly_dark",
        title={
            "text": title,
            "font": {"size": 16, "color": "#e6edf3"},
            "x": 0.01,
            "xanchor": "left",
        },
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        font={"family": "Inter, system-ui, sans-serif", "color": SLATE, "size": 12},
        margin={"l": 70, "r": 30, "t": 50, "b": 50},
        height=height,
        hovermode="x unified",
        legend={
            "bgcolor": TRANSPARENT,
            "bordercolor": GRID,
            "borderwidth": 1,
            "font": {"color": "#e6edf3", "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "right",
            "x": 1.0,
        },
    )
    axis_kwargs = {
        "showgrid": True,
        "gridcolor": GRID,
        "zeroline": False,
        "linecolor": GRID,
        "title_font": {"color": SLATE},
    }
    fig.update_xaxes(**axis_kwargs)
    fig.update_yaxes(**axis_kwargs)
    return fig


def wealth_fan_chart(
    output: _SimulationOutput,
    *,
    max_spaghetti: int = 0,
) -> go.Figure:
    """The star chart: a fan of simulated wealth paths.

    Shows a median line with shaded 10-90 and 25-75 percentile bands (built
    with ``fill='tonexty'`` translucent emerald shades so the bands layer
    into a fan), against a time axis in years.

    Parameters
    ----------
    output:
        The result of :func:`nesteggsim.simulate.simulate_retirement`.
    max_spaghetti:
        If > 0, overlay this many faint individual sample paths behind the
        bands for texture. Defaults to 0 (bands only) for a cleaner look.
    """
    balances = output.balances  # (n_paths, n_periods + 1)
    config: SimulationConfig = output.config
    n_periods = balances.shape[1] - 1
    years = np.arange(n_periods + 1) / config.periods_per_year

    p10, p25, p50, p75, p90 = (
        np.percentile(balances, q, axis=0) for q in (10, 25, 50, 75, 90)
    )

    fig = go.Figure()

    # Optional faint spaghetti behind the bands.
    if max_spaghetti > 0:
        n_show = min(max_spaghetti, balances.shape[0])
        for i in range(n_show):
            fig.add_trace(
                go.Scatter(
                    x=years,
                    y=balances[i],
                    mode="lines",
                    line={"color": "rgba(148, 163, 184, 0.06)", "width": 1},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # 10th percentile (invisible baseline for the outer band fill).
    fig.add_trace(
        go.Scatter(
            x=years, y=p10, mode="lines",
            line={"color": TRANSPARENT, "width": 0},
            name="10th pct", hoverinfo="skip", showlegend=False,
        )
    )
    # 90th percentile fills down to the 10th -> outer band.
    fig.add_trace(
        go.Scatter(
            x=years, y=p90, mode="lines",
            line={"color": TRANSPARENT, "width": 0},
            fill="tonexty", fillcolor=_BAND_FILL_OUTER,
            name="10th-90th pct",
            hovertemplate="90th pct: $%{y:,.0f}<extra></extra>",
        )
    )
    # 25th percentile (invisible baseline for the inner band fill).
    fig.add_trace(
        go.Scatter(
            x=years, y=p25, mode="lines",
            line={"color": TRANSPARENT, "width": 0},
            name="25th pct", hoverinfo="skip", showlegend=False,
        )
    )
    # 75th percentile fills down to the 25th -> inner band.
    fig.add_trace(
        go.Scatter(
            x=years, y=p75, mode="lines",
            line={"color": TRANSPARENT, "width": 0},
            fill="tonexty", fillcolor=_BAND_FILL_INNER,
            name="25th-75th pct",
            hovertemplate="75th pct: $%{y:,.0f}<extra></extra>",
        )
    )
    # Median line on top.
    fig.add_trace(
        go.Scatter(
            x=years, y=p50, mode="lines",
            line={"color": ACCENT_LIGHT, "width": 2.5},
            name="Median",
            hovertemplate="Median: $%{y:,.0f}<extra></extra>",
        )
    )

    _apply_base_layout(fig, title="Simulated wealth paths (percentile fan)", height=460)
    fig.update_xaxes(title_text="Years into retirement")
    fig.update_yaxes(title_text="Portfolio balance", tickprefix="$", tickformat=",.0f")
    return fig


def success_gauge(result: SimulationResult) -> go.Figure:
    """A Plotly gauge showing the probability of success (never depleting).

    The needle sits on a 0-100% arc with an emerald bar; a faint threshold
    marker at 90% gives the eye a reference for the common planning target.
    """
    pct = result.success_probability * 100.0
    bar_color = ACCENT if pct >= 90 else (ACCENT_LIGHT if pct >= 75 else AMBER)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 40, "color": "#e6edf3"}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": SLATE,
                    "tickfont": {"color": SLATE, "size": 10},
                    "ticksuffix": "%",
                },
                "bar": {"color": bar_color, "thickness": 0.7},
                "bgcolor": TRANSPARENT,
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 75], "color": "rgba(148, 163, 184, 0.06)"},
                    {"range": [75, 90], "color": "rgba(148, 163, 184, 0.10)"},
                    {"range": [90, 100], "color": "rgba(16, 185, 129, 0.10)"},
                ],
                "threshold": {
                    "line": {"color": SLATE, "width": 2},
                    "thickness": 0.75,
                    "value": 90,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        font={"family": "Inter, system-ui, sans-serif", "color": SLATE},
        margin={"l": 20, "r": 20, "t": 30, "b": 10},
        height=240,
        title={
            "text": "Probability of success",
            "font": {"size": 14, "color": "#e6edf3"},
            "x": 0.5,
            "xanchor": "center",
        },
    )
    return fig


def terminal_histogram(result: SimulationResult) -> go.Figure:
    """A histogram of terminal (final-period) portfolio balances.

    Depleted paths (terminal balance 0) show up as the leftmost bar; vertical
    markers annotate the 10th / 50th / 90th percentiles.
    """
    terminal = result.terminal_balances

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=terminal,
            nbinsx=60,
            marker={"color": ACCENT, "line": {"color": "#0e1117", "width": 0.5}},
            opacity=0.85,
            hovertemplate="Balance: $%{x:,.0f}<br>Paths: %{y}<extra></extra>",
            name="Terminal balance",
        )
    )

    pct = result.terminal_percentiles
    marker_colors = {10: AMBER, 50: ACCENT_LIGHT, 90: SLATE}
    for p, value in sorted(pct.items()):
        color = marker_colors.get(p, SLATE)
        fig.add_vline(
            x=value,
            line={"color": color, "width": 1.5, "dash": "dash"},
            annotation={"text": f"p{p}: ${value:,.0f}", "font": {"color": color, "size": 10}},
            annotation_position="top",
        )

    _apply_base_layout(fig, title="Distribution of terminal balances", height=380)
    fig.update_xaxes(title_text="Terminal portfolio balance", tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(title_text="Number of paths")
    fig.update_layout(bargap=0.05, showlegend=False)
    return fig


def sequence_comparison_chart(
    comparison: SequenceComparisonResult,
    *,
    periods_per_year: int = 1,
) -> go.Figure:
    """Side-by-side wealth trajectories for the sequence-of-returns demo.

    Plots the same return multiset applied forward (crash-first) vs reversed
    (crash-last) against the same withdrawal schedule, so the diverging
    terminal balances are visible despite identical average returns.
    """
    fwd_path = comparison.forward_balance_path
    rev_path = comparison.reversed_balance_path
    n_periods = len(fwd_path) - 1
    years = np.arange(n_periods + 1) / periods_per_year

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years, y=fwd_path, mode="lines+markers",
            line={"color": AMBER, "width": 2.5},
            marker={"size": 6},
            name="Crash first (forward)",
            hovertemplate="Crash-first: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years, y=rev_path, mode="lines+markers",
            line={"color": ACCENT, "width": 2.5},
            marker={"size": 6},
            name="Crash last (reversed)",
            hovertemplate="Crash-last: $%{y:,.0f}<extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="Sequence-of-returns risk: same returns, different order",
        height=380,
    )
    fig.update_xaxes(title_text="Years")
    fig.update_yaxes(title_text="Portfolio balance", tickprefix="$", tickformat=",.0f")
    return fig
