"""Time-series diagnostics of the health index, over every training engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.autocorrelation import autocorrelation, ljung_box_p
from src.analysis.health_index import HealthIndex
from src.analysis.stationarity import arch_lm_p, check_stationarity, phillips_perron_p
from src.analysis.structural_breaks import find_breaks
from src.config import project_path, save_json
from src.data.ingestion import load_train


def run_diagnostics(
    dataset: str,
    config: dict[str, Any],
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Test each engine separately and report the share with each result."""
    settings = config["analysis"]
    alpha = settings["significance"]
    df = load_train(dataset, config["data"]["max_rul"], data_dir)
    health_index = HealthIndex().fit(df, config["data"]["n_regimes"][dataset])
    df["health_index"] = health_index.transform(df)

    engines, acfs, pacfs = [], [], []
    for engine_id, engine in df.groupby("engine_id"):
        series = engine["health_index"].to_numpy(dtype=np.float64)
        change = np.diff(series)
        breaks = find_breaks(series, settings["min_segment"])
        acf, pacf = autocorrelation(change, settings["max_lag"])
        acfs.append(acf)
        pacfs.append(pacf)
        level, differenced = check_stationarity(series, alpha), check_stationarity(change, alpha)
        engines.append(
            {
                "engine_id": int(engine_id),
                "cycles": len(series),
                "rul_correlation": float(np.corrcoef(series, -engine["cycle"])[0, 1]),
                "verdict": level["verdict"] if level else "unclear",
                "verdict_after_differencing": differenced["verdict"] if differenced else "unclear",
                "phillips_perron_p": phillips_perron_p(series),
                "ljung_box_p": ljung_box_p(change),
                "arch_lm_p": arch_lm_p(change),
                "breaks": len(breaks),
                "cycles_left_at_last_break": len(series) - breaks[-1] - 1 if breaks else None,
            }
        )

    def share(key: str, test) -> float:
        return float(np.mean([test(engine[key]) for engine in engines]))

    def significant(p_value: float) -> bool:
        return p_value < alpha

    def median_by_lag(values: list[np.ndarray]) -> list[float]:
        """Median over engines, for the lags that every engine has."""
        lags = min(len(value) for value in values)
        return [float(median) for median in np.median([value[:lags] for value in values], axis=0)]

    last_breaks = [e["cycles_left_at_last_break"] for e in engines if e["breaks"]]
    report = {
        "dataset": dataset,
        "engines": len(engines),
        "significance": alpha,
        "health_index": {
            "explained_variance": health_index.explained_variance,
            "correlation_with_capped_rul": float(np.corrcoef(df["health_index"], df["rul"])[0, 1]),
        },
        "share_of_engines": {
            **{
                f"level_{verdict}": share("verdict", lambda value, v=verdict: value == v)
                for verdict in ("stationary", "non-stationary", "unclear")
            },
            **{
                f"differenced_{verdict}": share("verdict_after_differencing", lambda value, v=verdict: value == v)
                for verdict in ("stationary", "non-stationary", "unclear")
            },
            "unit_root_rejected_by_phillips_perron": share("phillips_perron_p", significant),
            "changes_autocorrelated": share("ljung_box_p", significant),
            "changing_variance": share("arch_lm_p", significant),
            "with_a_break": share("breaks", lambda count: count > 0),
        },
        "differenced_median_acf_by_lag": median_by_lag(acfs),
        "differenced_median_pacf_by_lag": median_by_lag(pacfs),
        "median_cycles_left_at_last_break": float(np.median(last_breaks)) if last_breaks else None,
        "per_engine": engines,
    }
    save_json(report, Path(results_dir or project_path("results_dir")) / f"diagnostics_{dataset}.json")
    return report
