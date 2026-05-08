"""Dashboard layout components."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html
from dash import dash_table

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


def _card_style(accent: str) -> dict:
	"""Get card styling."""
	return {
		"backgroundColor": COLORS["card_bg"],
		"border": f"1px solid {COLORS['border']}",
		"borderLeft": f"4px solid {accent}",
		"borderRadius": "10px",
		"padding": "12px 14px",
		"height": "100%",
	}


def _kpi_card(title: str, value_id: str, accent: str) -> dbc.Card:
	"""Create KPI card."""
	return dbc.Card(
		dbc.CardBody(
			[
				html.Div(title, style={"fontSize": "0.82rem", "color": COLORS["muted"], "marginBottom": "6px"}),
				html.Div("-", id=value_id, style={"fontSize": "2rem", "fontWeight": "700", "lineHeight": "1.1"}),
			]
		),
		style=_card_style(accent),
	)


def _fleet_controls() -> dbc.Row:
	"""Fleet overview control row."""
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


def build_fleet_tab() -> dbc.Container:
	"""Build fleet overview tab."""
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


def build_deep_dive_tab() -> dbc.Container:
	"""Build engine deep-dive tab."""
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


def build_comparison_tab() -> dbc.Container:
	"""Build model comparison tab."""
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


def build_tsa_tab() -> dbc.Container:
	"""Build time series analysis tab."""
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


def build_app_layout() -> dbc.Container:
	"""Build main app layout."""
	return dbc.Container(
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
					dcc.Tab(label="Fleet Overview", value="tab-fleet", children=[build_fleet_tab()]),
					dcc.Tab(label="Engine Deep Dive", value="tab-deep", children=[build_deep_dive_tab()]),
					dcc.Tab(label="Model Comparison", value="tab-model", children=[build_comparison_tab()]),
					dcc.Tab(label="Stationarity + TSA Diagnostics", value="tab-tsa", children=[build_tsa_tab()]),
				],
			),
		],
		fluid=True,
		style={"backgroundColor": COLORS["background"], "minHeight": "100vh", "paddingBottom": "24px"},
	)
