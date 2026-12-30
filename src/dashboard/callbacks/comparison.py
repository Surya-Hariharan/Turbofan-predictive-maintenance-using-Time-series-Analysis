"""Model comparison callbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output

from src.dashboard.callbacks._empty import empty_figure
from src.dashboard.utils import (
	MODEL_TYPES,
	load_model_comparison_table,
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


def register_comparison_callbacks(app):
	"""Register model comparison callbacks."""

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
		"""Update model comparison visualizations."""
		leaderboard = load_model_comparison_table().copy()
		numeric_cols = ["RMSE", "MAE", "NASA Score", "Training Time", "Params"]
		for column in numeric_cols:
			leaderboard[column] = pd.to_numeric(leaderboard[column], errors="coerce")

		style_conditional = []
		for metric in ["RMSE", "MAE", "NASA Score", "Training Time"]:
			if leaderboard[metric].isna().all():
				continue
			best_row = leaderboard[metric].idxmin()
			style_conditional.append(
				{
					"if": {"filter_query": f"{{Model}} = '{leaderboard.loc[best_row, 'Model']}' and {{Dataset}} = '{leaderboard.loc[best_row, 'Dataset']}'"},
					"backgroundColor": "rgba(0,204,150,0.14)",
					"border": f"1px solid {COLORS['healthy']}",
				}
			)

		# RMSE grouped bar chart
		rmse_rows = leaderboard.dropna(subset=["RMSE"])
		if rmse_rows.empty:
			rmse_fig = empty_figure("No model comparison results found", "RMSE per Model per Dataset")
		else:
			rmse_fig = px.bar(
				rmse_rows,
				x="Dataset",
				y="RMSE",
				color="Model",
				barmode="group",
				title="RMSE per Model per Dataset",
			)
			rmse_fig = _figure_template(rmse_fig)

		scored = {}
		for model in MODEL_TYPES:
			pred = load_predictions(dataset, model).dropna(subset=["rul_true", "rul_pred"])
			if not pred.empty:
				scored[model] = pred

		# NASA decomposition
		nasa_rows = []
		for model, pred in scored.items():
			early = float((np.exp((-pred.loc[pred["error"] < 0, "error"]) / 13.0) - 1.0).sum())
			late = float((np.exp((pred.loc[pred["error"] >= 0, "error"]) / 10.0) - 1.0).sum())
			nasa_rows.extend(
				[
					{"Model": model, "Penalty": "Early Penalty", "Value": early},
					{"Model": model, "Penalty": "Late Penalty", "Value": late},
				]
			)
		if not nasa_rows:
			nasa_fig = empty_figure("No scored predictions for this dataset", "NASA Score Decomposition by Model")
		else:
			nasa_fig = px.bar(
				pd.DataFrame(nasa_rows),
				x="Model",
				y="Value",
				color="Penalty",
				barmode="stack",
				title="NASA Score Decomposition by Model",
				color_discrete_map={"Early Penalty": COLORS["degrading"], "Late Penalty": COLORS["critical"]},
			)
			nasa_fig = _figure_template(nasa_fig)

		# Scatter plot
		scatter_df = scored.get(scatter_model)
		if scatter_df is None:
			scatter_fig = empty_figure(f"No scored predictions for {scatter_model.upper()} on {dataset}")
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

		# Residual heatmap
		residual_rows = []
		for model, pred in scored.items():
			pred = pred.copy()
			pred["bucket"] = pd.cut(pred["rul_true"], bins=[0, 25, 50, 75, 100, 125], right=False)
			grouped = pred.groupby("bucket", observed=False)["abs_error"].mean().dropna().reset_index()
			for _, row in grouped.iterrows():
				residual_rows.append({"Model": model, "Bucket": str(row["bucket"]), "MAE": float(row["abs_error"])})
		residual_df = pd.DataFrame(residual_rows)
		if residual_df.empty:
			residual_fig = empty_figure("No scored predictions for this dataset", "Residual Heatmap by True RUL Bucket")
		else:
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
		records = leaderboard.astype(object).where(leaderboard.notna(), None).to_dict("records")
		return records, columns, style_conditional, rmse_fig, nasa_fig, scatter_fig, residual_fig
