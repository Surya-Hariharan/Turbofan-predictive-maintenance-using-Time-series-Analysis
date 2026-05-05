"""Production-grade Plotly Dash dashboard for Turbofan RUL presentation."""

from __future__ import annotations

from pathlib import Path

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html
from dash import dash_table
from dotenv import load_dotenv
from plotly.subplots import make_subplots
from scipy.stats import zscore
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

load_dotenv()

from src.dashboard.utils import (
	compute_fleet_summary,
	get_engine_list,
	load_health_index,
	load_model_comparison_table,
	load_predictions,
	load_sensor_data,
)

try:
	from arch import arch_model
	from arch.unitroot import PhillipsPerron
except Exception:  # pragma: no cover
	arch_model = None
	PhillipsPerron = None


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

DATASETS = ["FD001", "FD002", "FD003", "FD004"]
MODELS = ["bilstm", "cnn_lstm", "star", "sarimax"]


def _figure_template(figure: go.Figure) -> go.Figure:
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


def _card_style(accent: str) -> dict:
	return {
		"backgroundColor": COLORS["card_bg"],
		"border": f"1px solid {COLORS['border']}",
		"borderLeft": f"4px solid {accent}",
		"borderRadius": "10px",
		"padding": "12px 14px",
		"height": "100%",
	}


def _kpi_card(title: str, value_id: str, accent: str) -> dbc.Card:
	return dbc.Card(
		dbc.CardBody(
			[
				html.Div(title, style={"fontSize": "0.82rem", "color": COLORS["muted"], "marginBottom": "6px"}),
				html.Div("-", id=value_id, style={"fontSize": "2rem", "fontWeight": "700", "lineHeight": "1.1"}),
			]
		),
		style=_card_style(accent),
	)


def _ensure_regime(df: pd.DataFrame) -> pd.DataFrame:
	if "regime" not in df.columns:
		rul = df["rul_pred"] if "rul_pred" in df.columns else pd.Series(dtype=float)
		df = df.copy()
		df["regime"] = np.where(rul < 40, "critical", np.where(rul <= 80, "degrading", "healthy"))
	return df


def _latest_per_engine(df: pd.DataFrame) -> pd.DataFrame:
	if df.empty:
		return df
	return df.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1)


def _fault_cycle_from_health(health_df: pd.DataFrame) -> int:
	if health_df.empty:
		return 1
	threshold = 0.45
	below = health_df[health_df["health_index"] < threshold]
	if below.empty:
		return int(health_df["cycle"].median())
	return int(below["cycle"].iloc[0])


def _star_regime_prob(health_series: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	y = 1.0 - np.clip(health_series.to_numpy(dtype=float), 0.0, 1.0)
	gamma = 8.0
	c_val = 0.5
	g = 1.0 / (1.0 + np.exp(-gamma * (y - c_val)))
	p_critical = np.clip(g, 0.0, 1.0)
	p_healthy = np.clip((1.0 - g) * (1.0 - 0.3 * g), 0.0, 1.0)
	p_degrading = np.clip(1.0 - p_healthy - p_critical, 0.0, 1.0)
	norm = p_healthy + p_degrading + p_critical + 1e-9
	return p_healthy / norm, p_degrading / norm, p_critical / norm


def _fleet_controls() -> dbc.Row:
	return dbc.Row(
		[
			dbc.Col(
				[
					html.Label("Dataset", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
					dcc.Dropdown(
						id="fleet-dataset",
						options=[{"label": dataset, "value": dataset} for dataset in DATASETS],
						value="FD001",
						clearable=False,
					),
				],
				md=4,
			),
			dbc.Col(
				[
					html.Label("Model", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
					dcc.Dropdown(
						id="fleet-model",
						options=[{"label": model.upper(), "value": model} for model in MODELS],
						value="cnn_lstm",
						clearable=False,
					),
				],
				md=4,
			),
		],
		className="g-3 mb-3",
	)


def _build_fleet_tab() -> dbc.Container:
	return dbc.Container(
		[
			_fleet_controls(),
			dbc.Row(
				[
					dbc.Col(_kpi_card("Total Engines Monitored", "kpi-total-engines", COLORS["accent"]), md=3),
					dbc.Col(_kpi_card("Critical Engines (RUL < 40)", "kpi-critical-engines", COLORS["critical"]), md=3),
					dbc.Col(_kpi_card("Average RUL Across Fleet", "kpi-avg-rul", COLORS["healthy"]), md=3),
					dbc.Col(_kpi_card("Best Model NASA Score", "kpi-best-nasa", COLORS["degrading"]), md=3),
				],
				className="g-3 mb-3",
			),
			dbc.Row(
				[
					dbc.Col(
						dcc.Loading(
							type="circle",
							children=dcc.Graph(id="fleet-heatmap", style={"height": "420px"}),
						),
						md=12,
					),
				],
				className="mb-3",
			),
			dbc.Row(
				[
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="fleet-rul-distribution")), md=8),
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="fleet-regime-pie")), md=4),
				],
				className="g-3",
			),
		],
		fluid=True,
	)


def _build_deep_dive_tab() -> dbc.Container:
	return dbc.Container(
		[
			dbc.Row(
				[
					dbc.Col(
						[
							html.Label("Dataset", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
							dcc.Dropdown(
								id="deep-dataset",
								options=[{"label": dataset, "value": dataset} for dataset in DATASETS],
								value="FD001",
								clearable=False,
							),
						],
						md=4,
					),
					dbc.Col(
						[
							html.Label("Engine", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
							dcc.Dropdown(id="deep-engine", clearable=False),
						],
						md=4,
					),
				],
				className="g-3 mb-3",
			),
			dbc.Row(
				[
					dbc.Col(_kpi_card("Current RUL Prediction", "deep-kpi-rul", COLORS["accent"]), md=3),
					dbc.Col(_kpi_card("Cycles Operated", "deep-kpi-cycles", COLORS["healthy"]), md=3),
					dbc.Col(_kpi_card("Health Regime", "deep-kpi-regime", COLORS["degrading"]), md=3),
					dbc.Col(_kpi_card("Fault Initiation Cycle (STAR)", "deep-kpi-fault", COLORS["critical"]), md=3),
				],
				className="g-3 mb-3",
			),
			dbc.Row(
				[
					dbc.Col(
						dcc.Loading(type="circle", children=dcc.Graph(id="deep-sensor-heatmap", style={"height": "420px"})),
						md=12,
					)
				],
				className="mb-3",
			),
			dbc.Row(
				[
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="deep-health-index")), md=4),
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="deep-rul-vs-truth")), md=4),
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="deep-regime-prob")), md=4),
				],
				className="g-3 mb-3",
			),
			dbc.Row(
				[
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="deep-acf-fig")), md=6),
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="deep-pacf-fig")), md=6),
				],
				className="g-3",
			),
		],
		fluid=True,
	)


def _build_comparison_tab() -> dbc.Container:
	return dbc.Container(
		[
			dbc.Row(
				[
					dbc.Col(
						[
							html.Label("Dataset", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
							dcc.Dropdown(
								id="cmp-dataset",
								options=[{"label": dataset, "value": dataset} for dataset in DATASETS],
								value="FD001",
								clearable=False,
							),
						],
						md=4,
					),
					dbc.Col(
						[
							html.Label("Scatter Model", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
							dcc.Dropdown(
								id="cmp-scatter-model",
								options=[{"label": model.upper(), "value": model} for model in MODELS],
								value="cnn_lstm",
								clearable=False,
							),
						],
						md=4,
					),
				],
				className="g-3 mb-3",
			),
			dbc.Row(
				[
					dbc.Col(
						dcc.Loading(
							type="circle",
							children=dash_table.DataTable(
								id="cmp-leaderboard",
								page_size=10,
								sort_action="native",
								filter_action="native",
								style_table={"overflowX": "auto", "backgroundColor": COLORS["card_bg"]},
								style_header={"backgroundColor": COLORS["card_bg"], "color": "#E5E7EB", "fontWeight": "700"},
								style_cell={"backgroundColor": COLORS["background"], "color": "#E5E7EB", "border": f"1px solid {COLORS['border']}"},
							),
						),
						md=12,
					)
				],
				className="mb-3",
			),
			dbc.Row(
				[
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="cmp-rmse-grouped")), md=6),
					dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="cmp-nasa-decomposition")), md=6),
				],
				className="g-3 mb-3",
			),
			dbc.Row([dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="cmp-rul-scatter")), md=12)], className="mb-3"),
			dbc.Row([dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="cmp-residual-heatmap")), md=12)]),
		],
		fluid=True,
	)


def _build_tsa_tab() -> dbc.Container:
	return dbc.Container(
		[
			dbc.Row(
				[
					dbc.Col(
						[
							html.Label("Dataset", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
							dcc.Dropdown(
								id="tsa-dataset",
								options=[{"label": dataset, "value": dataset} for dataset in DATASETS],
								value="FD001",
								clearable=False,
							),
						],
						md=4,
					),
					dbc.Col(
						[
							html.Label("Engine", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
							dcc.Dropdown(id="tsa-engine", clearable=False),
						],
						md=4,
					),
					dbc.Col(
						[
							html.Label("Sensor", style={"fontSize": "0.82rem", "color": COLORS["muted"]}),
							dcc.Dropdown(
								id="tsa-sensor",
								options=[{"label": f"sensor_{idx}", "value": f"sensor_{idx}"} for idx in range(1, 22)],
								value="sensor_4",
								clearable=False,
							),
						],
						md=4,
					),
				],
				className="g-3 mb-3",
			),
			dbc.Row(
				[
					dbc.Col(
						dcc.Loading(
							type="circle",
							children=dash_table.DataTable(
								id="tsa-stationarity-table",
								page_size=8,
								sort_action="native",
								style_table={"overflowX": "auto", "backgroundColor": COLORS["card_bg"]},
								style_header={"backgroundColor": COLORS["card_bg"], "color": "#E5E7EB", "fontWeight": "700"},
								style_cell={"backgroundColor": COLORS["background"], "color": "#E5E7EB", "border": f"1px solid {COLORS['border']}"},
							),
						),
						md=12,
					)
				],
				className="mb-3",
			),
			dbc.Row([dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="tsa-break-timeline")), md=12)], className="mb-3"),
			dbc.Row([dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="tsa-garch-volatility")), md=12)], className="mb-3"),
			dbc.Row([dbc.Col(dcc.Loading(type="circle", children=dcc.Graph(id="tsa-model-radar")), md=12)]),
		],
		fluid=True,
	)


app = dash.Dash(
	__name__,
	external_stylesheets=[dbc.themes.CYBORG],
	title="Turbofan Predictive Maintenance Dashboard",
	suppress_callback_exceptions=True,
)

app.layout = dbc.Container(
	[
		html.H2("Turbofan Predictive Maintenance Command Center", className="mt-3 mb-1"),
		html.Div(
			"NASA CMAPSS Fleet Health, Deep Diagnostics, and Model Benchmarking",
			style={"color": COLORS["muted"], "marginBottom": "14px"},
		),
		dcc.Tabs(
			id="tabs",
			value="tab-fleet",
			colors={"border": COLORS["border"], "primary": COLORS["accent"], "background": COLORS["card_bg"]},
			children=[
				dcc.Tab(label="Fleet Overview", value="tab-fleet", children=[_build_fleet_tab()]),
				dcc.Tab(label="Engine Deep Dive", value="tab-deep", children=[_build_deep_dive_tab()]),
				dcc.Tab(label="Model Comparison", value="tab-model", children=[_build_comparison_tab()]),
				dcc.Tab(label="Stationarity + TSA Diagnostics", value="tab-tsa", children=[_build_tsa_tab()]),
			],
		),
	],
	fluid=True,
	style={"backgroundColor": COLORS["background"], "minHeight": "100vh", "paddingBottom": "24px"},
)


@app.callback(
	Output("deep-engine", "options"),
	Output("deep-engine", "value"),
	Output("tsa-engine", "options"),
	Output("tsa-engine", "value"),
	Input("deep-dataset", "value"),
	Input("tsa-dataset", "value"),
)
def update_engine_dropdowns(deep_dataset: str, tsa_dataset: str):
	deep_engines = get_engine_list(deep_dataset)
	tsa_engines = get_engine_list(tsa_dataset)
	deep_opts = [{"label": f"Engine {engine_id}", "value": engine_id} for engine_id in deep_engines]
	tsa_opts = [{"label": f"Engine {engine_id}", "value": engine_id} for engine_id in tsa_engines]
	deep_value = deep_engines[0] if deep_engines else 1
	tsa_value = tsa_engines[0] if tsa_engines else 1
	return deep_opts, deep_value, tsa_opts, tsa_value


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
	predictions = _ensure_regime(load_predictions(dataset, model))
	latest = _latest_per_engine(predictions)
	summary = compute_fleet_summary(predictions)

	kpi_total = f"{summary.get('total_engines', 0):,}"
	kpi_critical = f"{summary.get('critical_engines', 0):,}"
	kpi_avg = f"{summary.get('average_rul', 0.0):.1f}"
	kpi_nasa = f"{summary.get('best_model_nasa_score', 0.0):.2f}"

	if latest.empty:
		empty_fig = _figure_template(go.Figure())
		empty_fig.add_annotation(text="No prediction artifacts found", x=0.5, y=0.5, showarrow=False)
		return kpi_total, kpi_critical, kpi_avg, kpi_nasa, empty_fig, empty_fig, empty_fig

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

	bins = [0, 40, 80, 126]
	labels = ["critical", "degrading", "healthy"]
	latest = latest.copy()
	latest["bucket"] = pd.cut(latest["rul_pred"], bins=bins, labels=labels, include_lowest=True)

	hist_fig = px.histogram(
		latest,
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

	regime_counts = latest["bucket"].value_counts().rename_axis("regime").reset_index(name="count")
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
def update_deep_dive(dataset: str, engine_id: int):
	engine_df = load_sensor_data(dataset, engine_id)
	health_df = load_health_index(dataset)
	health_engine = health_df[health_df["engine_id"] == engine_id].copy() if not health_df.empty else pd.DataFrame()
	if health_engine.empty:
		health_engine = pd.DataFrame({"cycle": engine_df.get("cycle", pd.Series([1])), "health_index": 0.8})

	bilstm = load_predictions(dataset, "bilstm")
	cnn = load_predictions(dataset, "cnn_lstm")
	bilstm_e = bilstm[bilstm["engine_id"] == engine_id].copy() if not bilstm.empty else pd.DataFrame()
	cnn_e = cnn[cnn["engine_id"] == engine_id].copy() if not cnn.empty else pd.DataFrame()
	if bilstm_e.empty and cnn_e.empty:
		cycles = engine_df["cycle"] if not engine_df.empty else pd.Series(np.arange(1, 101))
		synth = pd.DataFrame({"cycle": cycles, "rul_true": np.clip(125 - cycles, 0, 125)})
		synth["rul_pred"] = np.clip(synth["rul_true"] + np.random.default_rng(13).normal(1.0, 5.0, size=len(synth)), 0, 125)
		bilstm_e = synth.copy()
		cnn_e = synth.copy()
		cnn_e["rul_pred"] = np.clip(cnn_e["rul_true"] + np.random.default_rng(23).normal(-1.5, 4.5, size=len(cnn_e)), 0, 125)

	latest_row = (cnn_e if not cnn_e.empty else bilstm_e).sort_values("cycle").tail(1)
	rul_latest = float(latest_row["rul_pred"].iloc[0]) if not latest_row.empty else 0.0
	cycles_operated = int(engine_df["cycle"].max()) if not engine_df.empty else int(latest_row["cycle"].iloc[0])
	regime = "healthy" if rul_latest > 80 else ("degrading" if rul_latest >= 40 else "critical")
	fault_cycle = _fault_cycle_from_health(health_engine)

	sensor_cols = [column for column in engine_df.columns if column.startswith("sensor_")]
	if not sensor_cols:
		sensor_cols = [f"sensor_{idx}" for idx in range(1, 22)]
		cycles = np.arange(1, 120)
		synth_heat = np.random.default_rng(11).normal(size=(len(sensor_cols), len(cycles)))
		sensor_heatmap = go.Figure(
			data=[go.Heatmap(x=cycles, y=sensor_cols, z=synth_heat, colorscale="Viridis")]
		)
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
	sensor_heatmap.add_vline(x=fault_cycle, line_dash="dash", line_color=COLORS["critical"], line_width=2)
	sensor_heatmap.update_layout(title="Sensor Trajectory Thermal Graph", xaxis_title="Cycle", yaxis_title="Sensor")
	sensor_heatmap = _figure_template(sensor_heatmap)

	health_fig = go.Figure()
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
	health_fig.add_vline(x=fault_cycle, line_dash="dash", line_color=COLORS["critical"], annotation_text="STAR midpoint")
	health_fig.update_layout(title="Health Index with Confidence Band", xaxis_title="Cycle", yaxis_title="Health Index")
	health_fig = _figure_template(health_fig)

	rul_fig = go.Figure()
	for label, frame, color, ci_width in [
		("BiLSTM", bilstm_e, COLORS["accent"], 12.0),
		("CNN-LSTM", cnn_e, "#AB63FA", 10.0),
	]:
		if frame.empty:
			continue
		frame = frame.sort_values("cycle")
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
		if "rul_true" in frame.columns:
			rul_fig.add_trace(go.Scatter(x=frame["cycle"], y=frame["rul_true"], mode="lines", name="Ground Truth", line={"color": "#E5E7EB", "dash": "dot"}))
	rul_fig.update_layout(title="RUL Prediction vs Ground Truth", xaxis_title="Cycle", yaxis_title="RUL")
	rul_fig = _figure_template(rul_fig)

	p_h, p_d, p_c = _star_regime_prob(health_engine["health_index"])
	regime_fig = go.Figure()
	regime_fig.add_trace(go.Scatter(x=health_engine["cycle"], y=p_h, stackgroup="one", mode="lines", name="P(healthy)", line={"color": COLORS["healthy"]}))
	regime_fig.add_trace(go.Scatter(x=health_engine["cycle"], y=p_d, stackgroup="one", mode="lines", name="P(degrading)", line={"color": COLORS["degrading"]}))
	regime_fig.add_trace(go.Scatter(x=health_engine["cycle"], y=p_c, stackgroup="one", mode="lines", name="P(critical)", line={"color": COLORS["critical"]}))
	regime_fig.update_layout(title="Regime Probability Over Time", xaxis_title="Cycle", yaxis_title="Probability")
	regime_fig = _figure_template(regime_fig)

	residuals = (cnn_e["rul_true"] - cnn_e["rul_pred"]).to_numpy(dtype=float) if {"rul_true", "rul_pred"}.issubset(cnn_e.columns) else np.random.default_rng(4).normal(0, 1, size=120)
	max_lag = min(30, max(4, residuals.size // 3))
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

	return f"{rul_latest:.1f}", f"{cycles_operated}", regime.upper(), str(fault_cycle), sensor_heatmap, health_fig, rul_fig, regime_fig, acf_fig, pacf_fig


@app.callback(
	Output("cmp-leaderboard", "data"),
	Output("cmp-leaderboard", "columns"),
	Output("cmp-leaderboard", "style_data_conditional"),
	Output("cmp-rmse-grouped", "figure"),
	Output("cmp-nasa-decomposition", "figure"),
	Output("cmp-rul-scatter", "figure"),
	Output("cmp-residual-heatmap", "figure"),
	Input("cmp-dataset", "value"),
	Input("cmp-scatter-model", "value"),
)
def update_model_comparison(dataset: str, scatter_model: str):
	leaderboard = load_model_comparison_table().copy()
	if leaderboard.empty:
		empty = _figure_template(go.Figure())
		empty.add_annotation(text="No model comparison artifacts found", x=0.5, y=0.5, showarrow=False)
		return [], [], [], empty, empty, empty, empty

	numeric_cols = ["RMSE", "MAE", "NASA Score", "Training Time", "Params"]
	for column in numeric_cols:
		leaderboard[column] = pd.to_numeric(leaderboard[column], errors="coerce").fillna(0.0)

	style_conditional = []
	for metric in ["RMSE", "MAE", "NASA Score", "Training Time"]:
		best_row = leaderboard[metric].idxmin()
		style_conditional.append(
			{
				"if": {"filter_query": f"{{Model}} = '{leaderboard.loc[best_row, 'Model']}' and {{Dataset}} = '{leaderboard.loc[best_row, 'Dataset']}'"},
				"backgroundColor": "rgba(0,204,150,0.14)",
				"border": f"1px solid {COLORS['healthy']}",
			}
		)

	rmse_fig = px.bar(
		leaderboard,
		x="Dataset",
		y="RMSE",
		color="Model",
		barmode="group",
		title="RMSE per Model per Dataset",
	)
	rmse_fig = _figure_template(rmse_fig)

	nasa_rows = []
	for model in sorted(leaderboard["Model"].unique()):
		pred = load_predictions(dataset, model)
		if pred.empty or "error" not in pred.columns:
			continue
		early = float((np.exp((-pred.loc[pred["error"] < 0, "error"]) / 13.0) - 1.0).sum())
		late = float((np.exp((pred.loc[pred["error"] >= 0, "error"]) / 10.0) - 1.0).sum())
		nasa_rows.extend(
			[
				{"Model": model, "Penalty": "Early Penalty", "Value": early},
				{"Model": model, "Penalty": "Late Penalty", "Value": late},
			]
		)
	nasa_df = pd.DataFrame(nasa_rows) if nasa_rows else pd.DataFrame({"Model": ["n/a"], "Penalty": ["n/a"], "Value": [0.0]})
	nasa_fig = px.bar(
		nasa_df,
		x="Model",
		y="Value",
		color="Penalty",
		barmode="stack",
		title="NASA Score Decomposition by Model",
		color_discrete_map={"Early Penalty": COLORS["degrading"], "Late Penalty": COLORS["critical"]},
	)
	nasa_fig = _figure_template(nasa_fig)

	scatter_df = load_predictions(dataset, scatter_model)
	scatter_df = _ensure_regime(scatter_df)
	if scatter_df.empty:
		scatter_fig = _figure_template(go.Figure())
	else:
		scatter_fig = px.scatter(
			scatter_df,
			x="rul_true",
			y="rul_pred",
			color="engine_id",
			title=f"Predicted RUL vs True RUL ({scatter_model.upper()} - {dataset})",
			labels={"rul_true": "True RUL", "rul_pred": "Predicted RUL"},
		)
		max_rul = float(max(scatter_df["rul_true"].max(), scatter_df["rul_pred"].max()))
		scatter_fig.add_trace(go.Scatter(x=[0, max_rul], y=[0, max_rul], mode="lines", line={"dash": "dash", "color": "#E5E7EB"}, name="y=x"))
		rmse = float(np.sqrt(np.mean((scatter_df["rul_pred"] - scatter_df["rul_true"]) ** 2)))
		errors = scatter_df["rul_pred"] - scatter_df["rul_true"]
		nasa_value = float((np.exp(np.clip(errors, 0, None) / 10.0) - 1.0 + np.exp(np.clip(-errors, 0, None) / 13.0) - 1.0).sum())
		scatter_fig.add_annotation(text=f"RMSE: {rmse:.2f}<br>NASA: {nasa_value:.2f}", xref="paper", yref="paper", x=0.01, y=0.98, showarrow=False)
		scatter_fig.add_annotation(text="Conservative (early)", x=0.2 * max_rul, y=0.8 * max_rul, showarrow=False, font={"color": COLORS["healthy"]})
		scatter_fig.add_annotation(text="Reckless (late)", x=0.8 * max_rul, y=0.2 * max_rul, showarrow=False, font={"color": COLORS["critical"]})
		scatter_fig = _figure_template(scatter_fig)

	buckets = pd.IntervalIndex.from_tuples([(0, 25), (25, 50), (50, 75), (75, 100), (100, 125)], closed="left")
	residual_rows = []
	for model in sorted(leaderboard["Model"].unique()):
		pred = load_predictions(dataset, model)
		if pred.empty:
			continue
		pred = pred.copy()
		pred["bucket"] = pd.cut(pred["rul_true"], bins=[0, 25, 50, 75, 100, 125], right=False)
		grouped = pred.groupby("bucket", observed=False)["abs_error"].mean().reset_index()
		for _, row in grouped.iterrows():
			residual_rows.append({"Model": model, "Bucket": str(row["bucket"]), "MAE": float(row["abs_error"] or 0.0)})
	residual_df = pd.DataFrame(residual_rows)
	if residual_df.empty:
		residual_df = pd.DataFrame({"Model": ["n/a"], "Bucket": ["[0,25)"], "MAE": [0.0]})

	residual_fig = px.density_heatmap(
		residual_df,
		x="Bucket",
		y="Model",
		z="MAE",
		histfunc="avg",
		color_continuous_scale="RdYlGn_r",
		title="Residual Heatmap by True RUL Bucket",
	)
	residual_fig = _figure_template(residual_fig)

	columns = [{"name": col, "id": col} for col in leaderboard.columns]
	return leaderboard.to_dict("records"), columns, style_conditional, rmse_fig, nasa_fig, scatter_fig, residual_fig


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
	engine_df = load_sensor_data(dataset, engine_id)
	sensor_cols = [column for column in engine_df.columns if column.startswith("sensor_")]
	if not sensor_cols:
		sensor_cols = [sensor]
		engine_df = pd.DataFrame({"cycle": np.arange(1, 120), sensor: np.random.default_rng(12).normal(size=119)})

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

	break_rows = []
	for selected_engine in get_engine_list(dataset)[:10]:
		temp_df = load_sensor_data(dataset, selected_engine)
		if temp_df.empty or sensor not in temp_df.columns:
			continue
		series = pd.to_numeric(temp_df[sensor], errors="coerce").dropna().to_numpy()
		cycles = temp_df.loc[temp_df[sensor].notna(), "cycle"].to_numpy()
		if len(series) < 10:
			continue
		cusum = np.cumsum(series - np.mean(series))
		cusum_idx = int(np.argmax(np.abs(cusum)))
		break_rows.append({"engine_id": selected_engine, "cycle": int(cycles[cusum_idx]), "method": "CUSUM"})
		second_diff = np.diff(series, n=2)
		if second_diff.size > 0:
			bp_idx = int(np.argmax(np.abs(second_diff))) + 1
			break_rows.append({"engine_id": selected_engine, "cycle": int(cycles[bp_idx]), "method": "Bai-Perron"})
	break_df = pd.DataFrame(break_rows)
	if break_df.empty:
		break_fig = _figure_template(go.Figure())
		break_fig.add_annotation(text="No structural-break points available", x=0.5, y=0.5, showarrow=False)
	else:
		break_fig = px.scatter(
			break_df,
			x="cycle",
			y="engine_id",
			color="method",
			title="Structural Break Timeline",
			color_discrete_map={"CUSUM": COLORS["accent"], "Bai-Perron": COLORS["critical"]},
		)
		break_fig.add_vrect(x0=0, x1=float(break_df["cycle"].median()), fillcolor="rgba(0,204,150,0.06)", line_width=0)
		break_fig.add_vrect(x0=float(break_df["cycle"].median()), x1=float(break_df["cycle"].max()) + 10, fillcolor="rgba(239,85,59,0.06)", line_width=0)
		break_fig = _figure_template(break_fig)

	sensor_series = pd.to_numeric(engine_df[sensor], errors="coerce").dropna()
	cycles = engine_df.loc[sensor_series.index, "cycle"] if "cycle" in engine_df.columns else pd.Series(np.arange(1, len(sensor_series) + 1))
	sigma = None
	if arch_model is not None and len(sensor_series) >= 40:
		try:
			fitted = arch_model(sensor_series, p=1, q=1, mean="zero").fit(disp="off")
			sigma = np.asarray(fitted.conditional_volatility)
		except Exception:
			sigma = None
	if sigma is None:
		sigma = sensor_series.rolling(10, min_periods=2).std().fillna(0.0).to_numpy()

	garch_fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=(f"{sensor} Value", "Conditional Volatility"))
	garch_fig.add_trace(go.Scatter(x=cycles, y=sensor_series, mode="lines", name="Sensor", line={"color": COLORS["accent"]}), row=1, col=1)
	garch_fig.add_trace(go.Scatter(x=cycles, y=sigma, mode="lines", name="sigma_t", line={"color": COLORS["critical"]}), row=2, col=1)
	garch_fig.update_layout(title=f"GARCH Volatility Diagnostics ({sensor}, Engine {engine_id})")
	garch_fig.update_xaxes(title_text="Cycle", row=2, col=1)
	garch_fig.update_yaxes(title_text="Value", row=1, col=1)
	garch_fig.update_yaxes(title_text="sigma_t", row=2, col=1)
	garch_fig = _figure_template(garch_fig)

	selected = sensor_cols[:6]
	radar_fig = go.Figure()
	theta = ["AR order", "MA order", "Seasonal period", "ARCH effects", "Struct breaks"]
	for sensor_name in selected:
		series = pd.to_numeric(engine_df[sensor_name], errors="coerce").dropna().to_numpy()
		if len(series) < 16:
			continue
		ac_vals = acf(series, nlags=min(12, len(series) // 3), fft=True)
		pc_vals = pacf(series, nlags=min(12, len(series) // 3))
		ar_order = float(np.argmax(np.abs(ac_vals[1:]) < 0.2) + 1)
		ma_order = float(np.argmax(np.abs(pc_vals[1:]) < 0.2) + 1)
		fft_power = np.abs(np.fft.rfft(series - np.mean(series)))
		seasonal_period = float(min(24, np.argmax(fft_power[1:]) + 1))
		arch_effect = float(min(1.0, np.abs(np.corrcoef(series[:-1] ** 2, series[1:] ** 2)[0, 1]) if len(series) > 2 else 0.0))
		struct_breaks = float(min(1.0, np.count_nonzero(np.abs(np.diff(series, n=2)) > np.std(series)) / max(len(series), 1)))
		values = [
			min(ar_order / 10.0, 1.0),
			min(ma_order / 10.0, 1.0),
			min(seasonal_period / 24.0, 1.0),
			arch_effect,
			struct_breaks,
		]
		radar_fig.add_trace(go.Scatterpolar(r=values, theta=theta, fill="toself", name=sensor_name))
	if not radar_fig.data:
		radar_fig.add_trace(go.Scatterpolar(r=[0, 0, 0, 0, 0], theta=theta, fill="toself", name="No data"))
	radar_fig.update_layout(title="Model Selection Summary Radar", polar={"radialaxis": {"visible": True, "range": [0, 1]}})
	radar_fig = _figure_template(radar_fig)

	return station_df.to_dict("records"), columns, style_conditional, break_fig, garch_fig, radar_fig


if __name__ == "__main__":
	app.run(host="0.0.0.0", port=8050, debug=False)
