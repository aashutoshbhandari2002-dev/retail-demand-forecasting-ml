"""Plotly figures with one shared look.

Colours come from a palette checked for colour-blind separation. A colour always means the
same thing: blue is demand or the chosen model, orange the comparison, aqua returns.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"


def _style(figure: go.Figure, y_title: str, height: int = 360) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font={"color": INK},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        bargap=0.25,
        barcornerradius=4,
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickfont={"color": MUTED})
    figure.update_yaxes(
        title=y_title, gridcolor=GRID, zeroline=False, rangemode="tozero", tickfont={"color": MUTED}
    )
    return figure


def lines(
    frame: pd.DataFrame, x: str, series: dict[str, tuple[str, str]], y_title: str
) -> go.Figure:
    """``series`` maps a column to its label and colour."""
    figure = go.Figure()
    for column, (label, colour) in series.items():
        figure.add_scatter(
            x=frame[x],
            y=frame[column],
            name=label,
            mode="lines",
            line={"color": colour, "width": 2},
            hovertemplate="%{y:,.0f}",
        )
    figure.update_layout(showlegend=len(series) > 1)
    return _style(figure, y_title)


def bars(frame: pd.DataFrame, x: str, y: str, title: str, *, horizontal: bool = False) -> go.Figure:
    if horizontal:
        figure = go.Figure(
            go.Bar(
                x=frame[y],
                y=frame[x],
                orientation="h",
                marker_color=BLUE,
                hovertemplate="%{y}: %{x:,.0f}<extra></extra>",
            )
        )
        _style(figure, "", height=max(240, 32 * len(frame) + 60))
        figure.update_layout(hovermode="closest")
        figure.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
        figure.update_xaxes(title=title, showgrid=True, gridcolor=GRID)
        return figure
    figure = go.Figure(
        go.Bar(
            x=frame[x],
            y=frame[y],
            marker_color=BLUE,
            hovertemplate="%{x}: %{y:,.0f}<extra></extra>",
        )
    )
    _style(figure, title)
    return figure.update_layout(hovermode="closest")


def model_scores(runs: pd.DataFrame, metric: str, title: str, percent: bool) -> go.Figure:
    """Validation and test error of every model, side by side."""
    pattern = ".1%" if percent else ",.1f"
    figure = go.Figure()
    for period, label, colour in (
        ("validation", "Validation (used to choose)", BLUE),
        ("test", "Test (final check)", ORANGE),
    ):
        values = runs[f"{period}_{metric}"]
        figure.add_bar(
            x=runs["label"].str.replace(" (", "<br>(", regex=False),
            y=values,
            name=label,
            marker_color=colour,
            text=values,
            texttemplate=f"%{{text:{pattern}}}",
            textposition="outside",
            textfont={"color": INK},
            hovertemplate=f"%{{y:{pattern}}}",
        )
    _style(figure, title, height=400)
    if percent:
        figure.update_yaxes(tickformat=".0%")
    return figure


def history_and_forecast(
    history: pd.DataFrame, forecast: pd.DataFrame, holdout: pd.DataFrame, model_label: str
) -> go.Figure:
    figure = lines(
        history, "week_start", {"demand_units": ("Actual demand", INK)}, "Units per week"
    )
    if len(holdout):
        figure.add_scatter(
            x=holdout["week_start"],
            y=holdout["predicted"],
            name="Predicted in test period",
            mode="lines+markers",
            line={"color": ORANGE, "width": 2},
            marker={"size": 8},
            hovertemplate="%{y:,.0f}",
        )
    figure.add_scatter(
        x=forecast["week_start"],
        y=forecast["forecast_units"],
        name=f"Forecast: {model_label}",
        mode="lines+markers",
        line={"color": BLUE, "width": 2, "dash": "dot"},
        marker={"size": 8},
        hovertemplate="%{y:,.0f}",
    )
    return figure.update_layout(showlegend=True)
