"""Fleet overview callbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output

from src.dashboard.callbacks._empty import NO_VALUE, empty_figure
from src.dashboard.utils import (
	compute_fleet_summary,
	load_predictions,
)

COLORS = {
	"healthy": "#00CC96",
	"degrading": "#FFA15A",
	"critical": "#EF553B",
	"accent": "#636EFA",
	"background": "#111111",
	"card_bg": "#1E1E1E",
	"border": "#333333",
	"muted": "#9CA3AF",
}


def _figure_template(figure: go.Figure) -> go.Figure:
	"""Apply dark theme to figure."""
	figure.update_layout(
		template="plotly_dark",
		paper_bgcolor=COLORS["background"],
		plot_bgcolor=COLORS["background"],
		font={"color": "#E5E7EB"},
		margin={"l": 30, "r": 20, "t": 45, "b": 35},
		legend={"bgcolor": "rgba(0,0,0,0)", "borderwidth": 0},
	)
	figure.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)")
	figure.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)")
	return figure


def _latest_per_engine(df: pd.DataFrame) -> pd.DataFrame:
	"""Get latest prediction per engine."""
	if df.empty:
		return df
	return df.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1)


def _ensure_regime(df: pd.DataFrame) -> pd.DataFrame:
	"""Assign regime based on RUL prediction."""
	if "regime" not in df.columns:
		rul = df["rul_pred"] if "rul_pred" in df.columns else pd.Series(dtype=float)
		df = df.copy()
		df["regime"] = np.where(rul < 40, "critical", np.where(rul <= 80, "degrading", "healthy"))
	return df


def register_fleet_callbacks(app):
	"""Register fleet overview callbacks."""

	@app.callback(
		Output("kpi-total-engines", "children"),
		Output("kpi-critical-engines", "children"),
		Output("kpi-avg-rul", "children"),
		Output("kpi-best-nasa", "children"),
		Output("fleet-heatmap", "figure"),
		Output("fleet-rul-distribution", "figure"),
		Output("fleet-regime-pie", "figure"),
		Input("fleet-dataset", "value"),
		Input("fleet-model", "value"),
	)
	def update_fleet_overview(dataset: str, model: str):
		"""Update all fleet-level KPIs and visualizations."""
		predictions = _ensure_regime(load_predictions(dataset, model))
		latest = _latest_per_engine(predictions)
		summary = compute_fleet_summary(predictions)

		def kpi(name: str, fmt: str) -> str:
			value = summary[name]
			return NO_VALUE if value is None else format(value, fmt)

		kpi_total = kpi("total_engines", ",")
		kpi_critical = kpi("critical_engines", ",")
		kpi_avg = kpi("average_rul", ".1f")
		kpi_nasa = kpi("best_model_nasa_score", ".2f")

		if latest.empty:
			empty_fig = empty_figure("No predictions for this model and dataset. Run scripts/inference.py first.")
			return kpi_total, kpi_critical, kpi_avg, kpi_nasa, empty_fig, empty_fig, empty_fig

		# Build heatmap
		heatmap_fig = go.Figure()
		heatmap_fig.add_trace(
			go.Heatmap(
				x=latest["engine_id"],
				y=latest["cycle"],
				z=latest["rul_pred"],
				colorscale="RdYlGn_r",
				colorbar={"title": "Pred RUL"},
			)
		)
		critical = latest[latest["rul_pred"] < 40]
		if not critical.empty:
			heatmap_fig.add_trace(
				go.Scatter(
					x=critical["engine_id"],
					y=critical["cycle"],
					mode="markers",
					marker={"color": COLORS["critical"], "size": 10, "symbol": "x"},
					name="Critical Engines",
				)
			)
		heatmap_fig.update_layout(title="Fleet Thermal Heatmap (Latest Cycle)", xaxis_title="Engine ID", yaxis_title="Cycle")
		heatmap_fig = _figure_template(heatmap_fig)

		# Build distribution histogram
		bins = [0, 40, 80, 126]
		labels = ["critical", "degrading", "healthy"]
		latest_copy = latest.copy()
		latest_copy["bucket"] = pd.cut(latest_copy["rul_pred"], bins=bins, labels=labels, include_lowest=True)

		hist_fig = px.histogram(
			latest_copy,
			x="rul_pred",
			color="bucket",
			nbins=20,
			color_discrete_map={
				"healthy": COLORS["healthy"],
				"degrading": COLORS["degrading"],
				"critical": COLORS["critical"],
			},
			title="RUL Distribution Across Fleet",
		)
		hist_fig.update_layout(xaxis_title="Predicted RUL", yaxis_title="Engine Count")
		hist_fig = _figure_template(hist_fig)

		# Build regime pie chart
		regime_counts = latest_copy["bucket"].value_counts().rename_axis("regime").reset_index(name="count")
		pie_fig = px.pie(
			regime_counts,
			names="regime",
			values="count",
			color="regime",
			color_discrete_map={
				"healthy": COLORS["healthy"],
				"degrading": COLORS["degrading"],
				"critical": COLORS["critical"],
			},
			title="Regime Distribution",
			hole=0.35,
		)
		pie_fig = _figure_template(pie_fig)

		return kpi_total, kpi_critical, kpi_avg, kpi_nasa, heatmap_fig, hist_fig, pie_fig
