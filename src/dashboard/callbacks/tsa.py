"""Time series analysis callbacks."""

from __future__ import annotations

import pandas as pd
from dash import Input, Output
from statsmodels.tsa.stattools import adfuller, kpss

from src.dashboard.callbacks._empty import empty_figure
from src.dashboard.utils import get_engine_list, load_sensor_data

try:
	from arch.unitroot import PhillipsPerron
except Exception:
	PhillipsPerron = None


def _p_value(test) -> float | None:
	"""Run a test and return its rounded p-value, or None if it cannot be computed."""
	try:
		return round(float(test()), 4)
	except Exception:
		return None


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
		return opts, (engines[0] if engines else None)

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
	def update_tsa_diagnostics(dataset: str, engine_id: int | None, sensor: str):
		"""Update TSA diagnostics."""
		engine_df = load_sensor_data(dataset, engine_id)
		sensor_cols = [col for col in engine_df.columns if col.startswith("sensor_")]
		
		# Stationarity tests
		station_rows = []
		for sensor_name in sensor_cols[:12]:
			series = pd.to_numeric(engine_df[sensor_name], errors="coerce").dropna()
			if series.size < 12:
				continue
			adf_p = _p_value(lambda: adfuller(series, autolag="AIC")[1])
			kpss_p = _p_value(lambda: kpss(series, nlags="auto")[1])
			pp_p = _p_value(lambda: PhillipsPerron(series).pvalue) if PhillipsPerron is not None else None

			needs_diff = None
			if adf_p is not None and kpss_p is not None:
				needs_diff = adf_p > 0.05 or kpss_p < 0.05
			station_rows.append(
				{
					"Sensor": sensor_name,
					"ADF p-val": adf_p,
					"KPSS p-val": kpss_p,
					"PP p-val": pp_p,
					"Needs Differencing": "n/a" if needs_diff is None else ("Yes" if needs_diff else "No"),
					"Suggested d": None if needs_diff is None else int(needs_diff),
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

		# No pipeline step produces these results yet, so say so instead of drawing a chart.
		message = "Not available: this analysis is not connected to the dashboard yet"
		return (
			station_df.astype(object).where(station_df.notna(), None).to_dict("records"),
			columns,
			style_conditional,
			empty_figure(message, "Structural Breaks Timeline"),
			empty_figure(message, "GARCH Volatility Estimate"),
			empty_figure(message, "TSA Model Suitability Scores"),
		)
