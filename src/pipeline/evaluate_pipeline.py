"""Evaluation pipeline for RUL prediction models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.nasa_score import (
	interpret_nasa_score,
	nasa_score,
	nasa_score_per_engine,
	plot_nasa_score_breakdown,
)
from src.evaluation.residual_analysis import (
	check_residual_assumptions,
	compute_residuals,
	plot_residual_diagnostics,
)


def _ensure_output_dir(output_dir: Path) -> Path:
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	return output_dir


def run_full_evaluation(
	predictions_df: pd.DataFrame,
	model_name: str,
	output_dir: Path,
) -> dict[str, Any]:
	"""Compute metrics, diagnostics, and report artifacts for one model."""
	output_dir = _ensure_output_dir(output_dir)
	required = ["engine_id", "cycle", "rul_true", "rul_pred", "error", "abs_error"]
	missing = [column for column in required if column not in predictions_df.columns]
	if missing:
		raise ValueError(f"predictions_df is missing required columns: {missing}")

	y_true = predictions_df["rul_true"].to_numpy(dtype=float)
	y_pred = predictions_df["rul_pred"].to_numpy(dtype=float)
	residuals = compute_residuals(y_true, y_pred)
	rmse = float(np.sqrt(np.mean(residuals ** 2))) if residuals.size else float("nan")
	mae = float(np.mean(np.abs(residuals))) if residuals.size else float("nan")

	final_cycles = predictions_df.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1)
	nasa = float(nasa_score(final_cycles["rul_true"].to_numpy(dtype=float), final_cycles["rul_pred"].to_numpy(dtype=float))) if not final_cycles.empty else float("nan")
	per_engine = nasa_score_per_engine(
		final_cycles,
		pred_col="rul_pred",
		true_col="rul_true",
		engine_col="engine_id",
	)

	residual_plot_path = output_dir / f"residual_diagnostics_{model_name}.png"
	nasa_plot_path = output_dir / f"nasa_score_breakdown_{model_name}.png"
	report_path = output_dir / f"evaluation_report_{model_name}.md"

	plot_residual_diagnostics(y_true, y_pred, model_name=model_name, save_path=residual_plot_path)
	plot_nasa_score_breakdown(per_engine, save_path=nasa_plot_path)
	assumptions = check_residual_assumptions(residuals)
	interpretation = interpret_nasa_score(nasa)

	engine_table = per_engine.to_string(index=False) if not per_engine.empty else "No engine-level rows available."
	assumption_lines = "\n".join(
		f"- {name}: {'PASS' if info['passed'] else 'FAIL'} ({info['interpretation']})"
		for name, info in assumptions.items()
	)
	report_path.write_text(
		"\n".join(
			[
				f"# Evaluation Report - {model_name}",
				"",
				"## Summary Metrics",
				f"- RMSE: {rmse:.6f}",
				f"- MAE: {mae:.6f}",
				f"- NASA Score: {nasa:.6f}",
				f"- Interpretation: {interpretation}",
				"",
				"## Artifacts",
				f"- Residual diagnostics: {residual_plot_path.name}",
				f"- NASA score breakdown: {nasa_plot_path.name}",
				"",
				"## Residual Assumptions",
				assumption_lines,
				"",
				"## Per-Engine Breakdown",
				engine_table,
			],
			)
			+ "\n",
			encoding="utf-8",
	)

	return {
		"model": model_name,
		"rmse": rmse,
		"mae": mae,
		"nasa_score": nasa,
		"per_engine_breakdown": per_engine,
		"residual_plot_path": residual_plot_path,
		"nasa_plot_path": nasa_plot_path,
		"report_path": report_path,
		"residual_assumptions": assumptions,
	}


def compare_all_models(results: dict[str, dict[str, Any]], output_dir: Path) -> pd.DataFrame:
	"""Build a ranked leaderboard from multiple model evaluation dictionaries."""
	output_dir = _ensure_output_dir(output_dir)
	rows: list[dict[str, Any]] = []
	for model_name, metrics in results.items():
		rows.append(
			{
				"model": model_name,
				"dataset": metrics.get("dataset", "unknown"),
				"rmse": float(metrics.get("rmse", np.nan)),
				"mae": float(metrics.get("mae", np.nan)),
				"nasa_score": float(metrics.get("nasa_score", np.nan)),
				"train_time_s": float(metrics.get("train_time_s", np.nan)),
			}
		)

	table = pd.DataFrame(rows)
	if table.empty:
		return table

	for column in ["rmse", "mae", "nasa_score", "train_time_s"]:
		table[f"rank_{column}"] = table[column].rank(method="min", na_option="bottom")
	table["composite_rank"] = table[["rank_rmse", "rank_mae", "rank_nasa_score", "rank_train_time_s"]].mean(axis=1)
	table = table.sort_values(["composite_rank", "rmse", "mae"]).reset_index(drop=True)
	table["leader"] = ""
	table.loc[0, "leader"] = "★"

	table.to_csv(output_dir / "final_comparison_table.csv", index=False)
	(output_dir / "final_comparison_table.md").write_text(table.to_string(index=False) + "\n", encoding="utf-8")
	return table
