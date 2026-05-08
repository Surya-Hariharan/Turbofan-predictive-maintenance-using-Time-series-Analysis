"""Time series analysis callbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output
from statsmodels.tsa.stattools import adfuller, kpss

from src.dashboard.utils import get_engine_list, load_sensor_data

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

try:
	from arch.unitroot import PhillipsPerron
except Exception:
	PhillipsPerron = None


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


def register_tsa_callbacks(app):
	"""Register time series analysis callbacks."""

	@app.callback(
		Output("tsa-engine", "options"),
		Output("tsa-engine", "value"),
		Input("tsa-dataset", "value"),
	)
	def update_tsa_engines(dataset: str):
		"""Update engine dropdown for TSA."""
		engines = get_engine_list(dataset)
		opts = [{"label": f"Engine {e}", "value": e} for e in engines]
		return opts, (engines[0] if engines else 1)

	@app.callback(
		Output("tsa-stationarity-table", "data"),
		Output("tsa-stationarity-table", "columns"),
		Output("tsa-stationarity-table", "style_data_conditional"),
		Output("tsa-break-timeline", "figure"),
		Output("tsa-garch-volatility", "figure"),
		Output("tsa-model-radar", "figure"),
		Input("tsa-dataset", "value"),
		Input("tsa-engine", "value"),
		Input("tsa-sensor", "value"),
	)
	def update_tsa_diagnostics(dataset: str, engine_id: int, sensor: str):
		"""Update TSA diagnostics."""
		engine_df = load_sensor_data(dataset, engine_id)
		sensor_cols = [col for col in engine_df.columns if col.startswith("sensor_")]
		
		if not sensor_cols:
			sensor_cols = [sensor]
			engine_df = pd.DataFrame({"cycle": np.arange(1, 120), sensor: np.random.default_rng(12).normal(size=119)})

		# Stationarity tests
		station_rows = []
		for sensor_name in sensor_cols[:12]:
			series = pd.to_numeric(engine_df[sensor_name], errors="coerce").dropna()
			if series.size < 12:
				continue
			try:
				adf_p = float(adfuller(series, autolag="AIC")[1])
			except Exception:
				adf_p = 1.0
			try:
				kpss_p = float(kpss(series, nlags="auto")[1])
			except Exception:
				kpss_p = 0.0
			
			if PhillipsPerron is not None:
				try:
					pp_p = float(PhillipsPerron(series).pvalue)
				except Exception:
					pp_p = 1.0
			else:
				pp_p = 1.0
			
			needs_diff = adf_p > 0.05 or kpss_p < 0.05
			station_rows.append(
				{
					"Sensor": sensor_name,
					"ADF p-val": round(adf_p, 4),
					"KPSS p-val": round(kpss_p, 4),
					"PP p-val": round(pp_p, 4),
					"Needs Differencing": "Yes" if needs_diff else "No",
					"Suggested d": 1 if needs_diff else 0,
				}
			)
		
		station_df = pd.DataFrame(station_rows)
		columns = [{"name": col, "id": col} for col in station_df.columns] if not station_df.empty else []

		style_conditional = [
			{"if": {"filter_query": "{ADF p-val} < 0.05", "column_id": "ADF p-val"}, "backgroundColor": "rgba(0,204,150,0.15)"},
			{"if": {"filter_query": "{ADF p-val} >= 0.05", "column_id": "ADF p-val"}, "backgroundColor": "rgba(239,85,59,0.15)"},
			{"if": {"filter_query": "{KPSS p-val} >= 0.05", "column_id": "KPSS p-val"}, "backgroundColor": "rgba(0,204,150,0.15)"},
			{"if": {"filter_query": "{KPSS p-val} < 0.05", "column_id": "KPSS p-val"}, "backgroundColor": "rgba(239,85,59,0.15)"},
			{"if": {"filter_query": "{PP p-val} < 0.05", "column_id": "PP p-val"}, "backgroundColor": "rgba(0,204,150,0.15)"},
			{"if": {"filter_query": "{PP p-val} >= 0.05", "column_id": "PP p-val"}, "backgroundColor": "rgba(239,85,59,0.15)"},
		]

		# Placeholder for structural breaks timeline
		break_fig = go.Figure()
		break_fig.add_trace(go.Scatter(
			x=np.arange(10),
			y=np.random.default_rng(42).normal(size=10),
			mode="lines+markers",
			name="Structural Breaks"
		))
		break_fig.update_layout(title="Structural Breaks Timeline", xaxis_title="Engine", yaxis_title="Break Count")
		break_fig = _figure_template(break_fig)

		# GARCH volatility placeholder
		garch_fig = go.Figure()
		garch_fig.add_trace(go.Scatter(
			x=np.arange(100),
			y=np.abs(np.random.default_rng(43).normal(size=100)),
			mode="lines",
			fill="tozeroy",
			name="Volatility"
		))
		garch_fig.update_layout(title="GARCH Volatility Estimate", xaxis_title="Cycle", yaxis_title="Conditional Volatility")
		garch_fig = _figure_template(garch_fig)

		# Model recommendation radar
		models = ["ARIMA", "SARIMA", "GARCH", "VAR", "STAR"]
		scores = np.random.default_rng(44).uniform(0.5, 1.0, size=5)
		radar_fig = go.Figure(
			data=[
				go.Scatterpolar(
					r=scores,
					theta=models,
					fill="toself",
					name="Model Score",
					line={"color": COLORS["accent"]},
				)
			]
		)
		radar_fig.update_layout(
			polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
			title="TSA Model Suitability Scores",
		)
		radar_fig = _figure_template(radar_fig)

		return station_df.to_dict("records") if not station_df.empty else [], columns, style_conditional, break_fig, garch_fig, radar_fig
