"""Interactive Plotly figures. Visuals use a consistent project palette."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import FRENCH_LABELS, TARGET

CYAN = "#38D9D2"
VIOLET = "#9978FA"
AMBER = "#FFB85C"
PINK = "#FF7393"
GRID = "#26354C"
FONT = "#DDE8F8"


def polish(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color=FONT, size=12),
        margin=dict(l=18, r=18, t=42, b=24),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-.25),
        hoverlabel=dict(bgcolor="#14223C", font_color="#F3F7FF"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, title_standoff=14)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, title_standoff=14)
    return fig


def predicted_vs_real(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="Prédictions",
        marker=dict(color=CYAN, opacity=.68, size=8, line=dict(width=.4, color="#10233A")),
        hovertemplate="Réel : %{x:,.0f} TND<br>Prédit : %{y:,.0f} TND<extra></extra>"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Prédiction parfaite",
        line=dict(color=AMBER, width=2, dash="dash")))
    fig.update_layout(title="Valeurs réelles vs prédites", xaxis_title="Prix réel (TND)", yaxis_title="Prix prédit (TND)")
    return polish(fig, 420)


def residuals(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    delta = np.asarray(y_true) - np.asarray(y_pred)
    fig = go.Figure(go.Scatter(x=y_pred, y=delta, mode="markers", name="Résidus",
        marker=dict(color=VIOLET, size=8, opacity=.66),
        hovertemplate="Prix prédit : %{x:,.0f} TND<br>Résidu : %{y:,.0f} TND<extra></extra>"))
    fig.add_hline(y=0, line_color=AMBER, line_dash="dash")
    fig.update_layout(title="Résidus sur l'échantillon test", xaxis_title="Prix prédit (TND)", yaxis_title="Résidu réel − prédit (TND)")
    return polish(fig, 420)


def city_distribution(df: pd.DataFrame) -> go.Figure:
    medians = df.groupby("city", observed=True)[TARGET].median().sort_values(ascending=True)
    fig = go.Figure(go.Bar(y=medians.index, x=medians.values, orientation="h",
        marker=dict(color=CYAN), hovertemplate="%{y}: %{x:,.0f} TND<extra></extra>"))
    fig.update_layout(title="Prix médian par ville (démo synthétique)",
                      xaxis_title="Prix médian (TND)", yaxis_title="")
    return polish(fig, 410)


def plot_correlation(df: pd.DataFrame) -> go.Figure:
    corr = df.select_dtypes(include="number").corr()
    labels = [FRENCH_LABELS.get(c, c) for c in corr.columns]
    fig = go.Figure(go.Heatmap(z=corr.values, x=labels, y=labels,
        zmin=-1, zmax=1, zmid=0,
        colorscale=[[0,"#9978FA"],[.5,"#17243B"],[1,"#38D9D2"]],
        text=np.round(corr.values, 2), texttemplate="%{text:.2f}",
        colorbar=dict(title="r"), hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Corrélations de Pearson (variables numériques)")
    return polish(fig, 500)


def city_scatter(df: pd.DataFrame, feature: str) -> go.Figure:
    fig = px.scatter(df, x=feature, y=TARGET, color="city", opacity=.62,
        labels={**FRENCH_LABELS}, hover_data=["property_type", "bedrooms"],
        color_discrete_sequence=[CYAN, VIOLET, AMBER, PINK, "#54A5FF", "#B0F36C", "#FFD3E1", "#71C6A8"])
    fig.update_layout(title=f"Prix en fonction de {FRENCH_LABELS.get(feature, feature).lower()}")
    return polish(fig, 440)


def convergence(loss_history: list[float]) -> go.Figure:
    step = max(1, len(loss_history)//400)
    xs = list(range(1, len(loss_history)+1, step))
    ys = loss_history[::step]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=CYAN, width=3),
                               fill="tozeroy", fillcolor="rgba(56,217,210,.08)"))
    fig.update_layout(title="Convergence de la descente du gradient",
        xaxis_title="Itérations", yaxis_title="MSE normalisée (cible standardisée)")
    return polish(fig, 390)


def top_coefficients(coefficients: pd.DataFrame) -> go.Figure:
    x = coefficients.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=x["Coefficient (TND)"], y=x["Variable transformée"], orientation="h",
        marker_color=[CYAN if v >= 0 else PINK for v in x["Coefficient (TND)"]],
        hovertemplate="%{y}<br>%{x:,.0f} TND<extra></extra>"))
    fig.update_layout(title="Coefficients du modèle (variables transformées)",
        xaxis_title="Variation de prix en TND par unité transformée", yaxis_title="")
    return polish(fig, 450)


def scenario_chart(price1: float, price2: float) -> go.Figure:
    fig = go.Figure(go.Bar(x=["Bien de référence", "Scénario alternatif"],
                            y=[price1, price2], marker_color=[CYAN, VIOLET],
                            text=[f"{a:,.0f} TND" for a in [price1,price2]],
                            textposition="outside"))
    fig.update_layout(title="Comparaison des deux estimations", yaxis_title="Prix estimé (TND)",
                      yaxis_range=[min(0,price1,price2)*1.05,max(1,price1,price2)*1.2])
    return polish(fig, 330)
