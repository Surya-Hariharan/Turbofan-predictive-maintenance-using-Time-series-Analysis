"""Reading, checking, scaling and windowing the data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import REPO_ROOT, project_path
from src.data.ingestion import FEATURES, SETTINGS, find_file, load_cmapss, load_test, load_train
from src.data.preprocessing import (
    KalmanDenoiser,
    RegimeScaler,
    denoise,
    make_windows,
    prepare_training_data,
    split_engines,
)
from tests.conftest import TEST_LENGTHS, TEST_RUL, TRAIN_LENGTHS

KALMAN_ON = {"enabled": True, "process_variance": 1e-3, "measurement_variance": 1e-2}


def test_training_labels_count_down_to_zero_and_are_capped(data_dir):
    df = load_train("FD001", max_rul=30, data_dir=data_dir)
    first = df[df["engine_id"] == 1]["rul"].tolist()
    assert first == [min(30, TRAIN_LENGTHS[0] - cycle) for cycle in range(1, TRAIN_LENGTHS[0] + 1)]


def test_test_labels_end_at_nasas_value(data_dir):
    df = load_test("FD001", data_dir)
    assert df.groupby("engine_id")["rul"].last().tolist() == TEST_RUL
    assert df.groupby("engine_id")["rul"].first().tolist() == [
        r + n - 1 for r, n in zip(TEST_RUL, TEST_LENGTHS, strict=True)
    ]


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda lines: [lines[0].rsplit(" ", 1)[0] + " nan", *lines[1:]], "missing values in \\['sensor_21'\\]"),
        (lambda lines: [lines[0], *lines], "cycles must run"),
        (lambda lines: [lines[0], *lines[2:]], "cycles must run"),
        (lambda lines: [line.rsplit(" ", 1)[0] for line in lines], "expected 26 columns, got 25"),
    ],
    ids=["missing cell", "duplicate row", "skipped cycle", "missing column"],
)
def test_bad_files_are_rejected(tmp_path, data_dir, damage, message):
    lines = (data_dir / "test_FD001.txt").read_text().splitlines()
    path = tmp_path / "bad.txt"
    path.write_text("\n".join(damage(lines)))
    with pytest.raises(ValueError, match=message):
        load_cmapss(path)


def test_engine_and_rul_counts_must_match(tmp_path, data_dir):
    (tmp_path / "test_FD001.txt").write_text((data_dir / "test_FD001.txt").read_text())
    (tmp_path / "RUL_FD001.txt").write_text("20\n60\n")
    with pytest.raises(ValueError, match="3 test engines but 2 RUL values"):
        load_test("FD001", tmp_path)


def test_unknown_dataset_and_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Unknown dataset"):
        find_file("train", "../FD001", tmp_path)
    with pytest.raises(FileNotFoundError, match="train_FD001.txt"):
        find_file("train", "FD001", tmp_path)


def test_engines_are_never_in_both_parts(data_dir):
    df = load_train("FD001", 125, data_dir)
    train, val = split_engines(df, 0.34, seed=1)
    assert set(train["engine_id"]) | set(val["engine_id"]) == set(df["engine_id"])
    assert not set(train["engine_id"]) & set(val["engine_id"])
    assert val["engine_id"].nunique() == 2


def test_scaler_ignores_validation_engines(data_dir, config):
    df = load_train("FD001", 125, data_dir)
    _, val = split_engines(df, 0.2, seed=42)
    changed = df.copy()
    changed.loc[val.index, "sensor_2"] += 1e6
    original = prepare_training_data(df, 1, config["data"], seed=42)
    after = prepare_training_data(changed, 1, config["data"], seed=42)
    np.testing.assert_array_equal(original.scaler.mean, after.scaler.mean)
    np.testing.assert_array_equal(original.X_train, after.X_train)
    assert not np.array_equal(original.X_val, after.X_val)


def test_each_flight_condition_is_scaled_separately():
    rng = np.random.default_rng(0)
    regime = np.repeat([0, 1], 200)
    df = pd.DataFrame(rng.normal(0, 1, (400, len(FEATURES))), columns=FEATURES)
    df[SETTINGS] = np.where(regime[:, None] == 0, [0.0, 0.0, 100.0], [42.0, 0.84, 100.0])
    df["sensor_2"] += regime * 500
    scaled = RegimeScaler(2).fit(df).transform(df)[:, FEATURES.index("sensor_2")]
    for k in (0, 1):
        assert scaled[regime == k].mean() == pytest.approx(0, abs=1e-5)
        assert scaled[regime == k].std() == pytest.approx(1, abs=1e-5)


def test_constant_features_become_zero(data_dir):
    df = load_train("FD001", 125, data_dir)
    df["sensor_1"] = 518.67
    scaled = RegimeScaler(1).fit(df).transform(df)
    assert np.isfinite(scaled).all()
    assert np.abs(scaled[:, FEATURES.index("sensor_1")]).max() < 1e-6


def test_windows_end_at_each_cycle():
    features = np.arange(10, dtype=np.float32).reshape(5, 2)
    windows = make_windows(features, 3)
    assert windows.shape == (3, 3, 2)
    np.testing.assert_array_equal(windows[0], features[:3])
    np.testing.assert_array_equal(windows[-1], features[-3:])
    assert make_windows(features, 6).shape == (0, 6, 2)


def test_padded_windows_cover_every_cycle():
    features = np.arange(10, dtype=np.float32).reshape(5, 2)
    windows = make_windows(features, 4, pad=True)
    assert len(windows) == 5
    np.testing.assert_array_equal(windows[0], np.repeat(features[:1], 4, axis=0))
    np.testing.assert_array_equal(windows[-1], features[-4:])


def test_training_windows_do_not_cross_engines(data_dir, config):
    data = prepare_training_data(load_train("FD001", 125, data_dir), 1, config["data"], seed=42)
    assert len(data.X_train) + len(data.X_val) == sum(length - 29 for length in TRAIN_LENGTHS)
    assert data.y_val.min() == 0


def test_kalman_filter_smooths_without_looking_ahead():
    series = np.random.default_rng(0).normal(0, 1, (60, 2)).astype(np.float32)
    filtered = denoise(series, KALMAN_ON)
    assert np.diff(filtered, axis=0).std() < 0.5 * np.diff(series, axis=0).std()
    np.testing.assert_array_equal(filtered[:30], denoise(series[:30], KALMAN_ON))
    assert KalmanDenoiser.from_settings({**KALMAN_ON, "enabled": False}) is None


def test_paths_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert project_path("checkpoint_dir") == REPO_ROOT / "models" / "checkpoints"


@pytest.mark.parametrize(
    "dataset, train_engines, test_engines",
    [("FD001", 100, 100), ("FD002", 260, 259), ("FD003", 100, 100), ("FD004", 249, 248)],
)
def test_real_data_if_present(dataset, train_engines, test_engines):
    """Checks the downloaded NASA files. Skipped when they are absent, e.g. in CI."""
    try:
        train, test = load_train(dataset, 125), load_test(dataset)
    except FileNotFoundError:
        pytest.skip("NASA data not downloaded")
    assert train["engine_id"].nunique() == train_engines
    assert test["engine_id"].nunique() == test_engines
