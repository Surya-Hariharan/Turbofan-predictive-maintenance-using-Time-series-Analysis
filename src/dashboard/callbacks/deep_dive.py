"""Engine deep-dive callbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output
from scipy.stats import zscore
from statsmodels.tsa.stattools import acf, pacf

from src.dashboard.callbacks._empty import NO_VALUE, empty_figure
from src.dashboard.utils import (
	get_engine_list,
	load_health_index,
	load_predictions,
	load_sensor_data,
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


def _fault_cycle_from_health(health_df: pd.DataFrame) -> int | None:
	"""First cycle where the health index falls below the threshold, if it does."""
	below = health_df[health_df["health_index"] < 0.45]
	return None if below.empty else int(below["cycle"].iloc[0])


def _star_regime_prob(health_series: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Compute STAR regime probabilities from health index."""
	y = 1.0 - np.clip(health_series.to_numpy(dtype=float), 0.0, 1.0)
	gamma = 8.0
	c_val = 0.5
	g = 1.0 / (1.0 + np.exp(-gamma * (y - c_val)))
	p_critical = np.clip(g, 0.0, 1.0)
	p_healthy = np.clip((1.0 - g) * (1.0 - 0.3 * g), 0.0, 1.0)
	p_degrading = np.clip(1.0 - p_healthy - p_critical, 0.0, 1.0)
	norm = p_healthy + p_degrading + p_critical + 1e-9
	return p_healthy / norm, p_degrading / norm, p_critical / norm


def _health_figure(health_engine: pd.DataFrame, fault_cycle: int | None) -> go.Figure:
	"""Plot the health index, marking the fault cycle when there is one."""
	health_fig = go.Figure()
	if fault_cycle is not None:
		health_fig.add_vrect(x0=0, x1=fault_cycle, fillcolor="rgba(0,204,150,0.08)", line_width=0)
		health_fig.add_vrect(x0=fault_cycle, x1=max(float(health_engine["cycle"].max()), fault_cycle + 1), fillcolor="rgba(239,85,59,0.08)", line_width=0)
	health_fig.add_trace(
		go.Scatter(
			x=health_engine["cycle"],
			y=health_engine["health_index"],
			mode="lines",
			line={"color": COLORS["accent"], "width": 2},
			name="Health Index",
		)
	)
	ci = 0.08
	health_fig.add_trace(
		go.Scatter(
			x=pd.concat([health_engine["cycle"], health_engine["cycle"].iloc[::-1]]),
			y=pd.concat([
				np.clip(health_engine["health_index"] + ci, 0, 1),
				np.clip(health_engine["health_index"].iloc[::-1] - ci, 0, 1),
			]),
			fill="toself",
			fillcolor="rgba(99,110,250,0.18)",
			line={"color": "rgba(0,0,0,0)"},
			hoverinfo="skip",
			name="Confidence Band",
		)
	)
	if fault_cycle is not None:
		health_fig.add_vline(x=fault_cycle, line_dash="dash", line_color=COLORS["critical"], annotation_text="STAR midpoint")
	health_fig.update_layout(title="Health Index with Confidence Band", xaxis_title="Cycle", yaxis_title="Health Index")
	health_fig = _figure_template(health_fig)
	return health_fig


def _regime_figure(health_engine: pd.DataFrame) -> go.Figure:
	"""Plot regime probabilities derived from the health index."""
	p_h, p_d, p_c = _star_regime_prob(health_engine["health_index"])
	regime_fig = go.Figure()
	regime_fig.add_trace(go.Scatter(x=health_engine["cycle"], y=p_h, stackgroup="one", mode="lines", name="P(healthy)", line={"color": COLORS["healthy"]}))
	regime_fig.add_trace(go.Scatter(x=health_engine["cycle"], y=p_d, stackgroup="one", mode="lines", name="P(degrading)", line={"color": COLORS["degrading"]}))
	regime_fig.add_trace(go.Scatter(x=health_engine["cycle"], y=p_c, stackgroup="one", mode="lines", name="P(critical)", line={"color": COLORS["critical"]}))
	regime_fig.update_layout(title="Regime Probability Over Time", xaxis_title="Cycle", yaxis_title="Probability")
	regime_fig = _figure_template(regime_fig)
	return regime_fig


def _autocorrelation_figures(residuals: np.ndarray) -> tuple[go.Figure, go.Figure]:
	"""Plot ACF and PACF, or say there are too few varying residuals to compute them."""
	if residuals.size < 12 or np.ptp(residuals) == 0:
		message = "Not enough prediction residuals for this engine"
		return empty_figure(message, "ACF"), empty_figure(message, "PACF")
	max_lag = min(30, residuals.size // 3)
	acf_vals = acf(residuals, nlags=max_lag, fft=True)
	pacf_vals = pacf(residuals, nlags=max_lag)
	signif = 1.96 / np.sqrt(max(len(residuals), 1))

	acf_fig = go.Figure(go.Bar(x=np.arange(len(acf_vals)), y=acf_vals, marker_color=COLORS["accent"]))
	acf_fig.add_hline(y=signif, line_dash="dash", line_color=COLORS["critical"])
	acf_fig.add_hline(y=-signif, line_dash="dash", line_color=COLORS["critical"])
	acf_fig.update_layout(title="ACF of Health Index Residuals", xaxis_title="Lag", yaxis_title="ACF")
	acf_fig = _figure_template(acf_fig)

	pacf_fig = go.Figure(go.Bar(x=np.arange(len(pacf_vals)), y=pacf_vals, marker_color="#AB63FA"))
	pacf_fig.add_hline(y=signif, line_dash="dash", line_color=COLORS["critical"])
	pacf_fig.add_hline(y=-signif, line_dash="dash", line_color=COLORS["critical"])
	pacf_fig.update_layout(title="PACF of Health Index Residuals", xaxis_title="Lag", yaxis_title="PACF")
	pacf_fig = _figure_template(pacf_fig)
	return acf_fig, pacf_fig


def register_deep_dive_callbacks(app):
	"""Register engine deep-dive callbacks."""

	@app.callback(
		Output("deep-engine", "options"),
		Output("deep-engine", "value"),
		Input("deep-dataset", "value"),
	)
	def update_deep_engines(dataset: str):
		"""Update engine dropdown."""
		engines = get_engine_list(dataset)
		opts = [{"label": f"Engine {e}", "value": e} for e in engines]
		return opts, (engines[0] if engines else None)

	@app.callback(
		Output("deep-kpi-rul", "children"),
		Output("deep-kpi-cycles", "children"),
		Output("deep-kpi-regime", "children"),
		Output("deep-kpi-fault", "children"),
		Output("deep-sensor-heatmap", "figure"),
		Output("deep-health-index", "figure"),
		Output("deep-rul-vs-truth", "figure"),
		Output("deep-regime-prob", "figure"),
		Output("deep-acf-fig", "figure"),
		Output("deep-pacf-fig", "figure"),
		Input("deep-dataset", "value"),
		Input("deep-engine", "value"),
	)
	def update_deep_dive(dataset: str, engine_id: int | None):
		"""Update all deep-dive visualizations."""
		engine_df = load_sensor_data(dataset, engine_id)
		health_df = load_health_index(dataset)
		health_engine = health_df[health_df["engine_id"] == engine_id].sort_values("cycle")

		bilstm = load_predictions(dataset, "bilstm")
		cnn = load_predictions(dataset, "cnn_lstm")
		bilstm_e = bilstm[bilstm["engine_id"] == engine_id].sort_values("cycle")
		cnn_e = cnn[cnn["engine_id"] == engine_id].sort_values("cycle")
		primary = cnn_e if not cnn_e.empty else bilstm_e

		rul_text, regime_text = NO_VALUE, NO_VALUE
		if not primary.empty:
			rul_latest = float(primary["rul_pred"].iloc[-1])
			rul_text = f"{rul_latest:.1f}"
			regime_text = "HEALTHY" if rul_latest > 80 else ("DEGRADING" if rul_latest >= 40 else "CRITICAL")
		cycles_source = engine_df if not engine_df.empty else primary
		cycles_text = str(int(cycles_source["cycle"].max())) if not cycles_source.empty else NO_VALUE
		fault_cycle = _fault_cycle_from_health(health_engine)
		fault_text = str(fault_cycle) if fault_cycle is not None else NO_VALUE

		# Sensor heatmap
		sensor_cols = [col for col in engine_df.columns if col.startswith("sensor_")]
		if engine_df.empty:
			sensor_heatmap = empty_figure("No sensor data for this engine", "Sensor Trajectory Thermal Graph")
		else:
			normalized = engine_df[sensor_cols].apply(lambda col: zscore(col, nan_policy="omit"))
			sensor_heatmap = go.Figure(
				data=[
					go.Heatmap(
						x=engine_df["cycle"],
						y=sensor_cols,
						z=normalized.T,
						colorscale="Viridis",
						colorbar={"title": "Norm Value"},
					)
				]
			)
			if fault_cycle is not None:
				sensor_heatmap.add_vline(x=fault_cycle, line_dash="dash", line_color=COLORS["critical"], line_width=2)
			sensor_heatmap.update_layout(title="Sensor Trajectory Thermal Graph", xaxis_title="Cycle", yaxis_title="Sensor")
			sensor_heatmap = _figure_template(sensor_heatmap)

		if health_engine.empty:
			health_fig = empty_figure("No health index for this engine", "Health Index")
			regime_fig = empty_figure("No health index for this engine", "Regime Probability Over Time")
		else:
			health_fig = _health_figure(health_engine, fault_cycle)
			regime_fig = _regime_figure(health_engine)

		# RUL comparison
		rul_fig = go.Figure()
		for label, frame, color, ci_width in [
			("BiLSTM", bilstm_e, COLORS["accent"], 12.0),
			("CNN-LSTM", cnn_e, "#AB63FA", 10.0),
		]:
			if frame.empty:
				continue
			rul_fig.add_trace(go.Scatter(x=frame["cycle"], y=frame["rul_pred"], mode="lines", name=f"{label} Pred", line={"color": color}))
			lower = np.clip(frame["rul_pred"] - ci_width, 0, 125)
			upper = np.clip(frame["rul_pred"] + ci_width, 0, 125)
			rul_fig.add_trace(
				go.Scatter(
					x=pd.concat([frame["cycle"], frame["cycle"].iloc[::-1]]),
					y=pd.concat([upper, lower.iloc[::-1]]),
					fill="toself",
					fillcolor=f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},0.12)" if color.startswith("#") else "rgba(99,110,250,0.12)",
					line={"color": "rgba(0,0,0,0)"},
					hoverinfo="skip",
					showlegend=False,
				)
			)
			if frame["rul_true"].notna().any():
				rul_fig.add_trace(go.Scatter(x=frame["cycle"], y=frame["rul_true"], mode="lines", name="Ground Truth", line={"color": "#E5E7EB", "dash": "dot"}))
		rul_fig.update_layout(title="RUL Prediction vs Ground Truth", xaxis_title="Cycle", yaxis_title="RUL")
		rul_fig = _figure_template(rul_fig)
		if primary.empty:
			rul_fig = empty_figure("No predictions for this engine. Run scripts/inference.py first.", "RUL Prediction vs Ground Truth")

		residuals = (primary["rul_true"] - primary["rul_pred"]).dropna().to_numpy(dtype=float)
		acf_fig, pacf_fig = _autocorrelation_figures(residuals)

		return rul_text, cycles_text, regime_text, fault_text, sensor_heatmap, health_fig, rul_fig, regime_fig, acf_fig, pacf_fig
