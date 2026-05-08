from __future__ import annotations

import numpy as np


def add_gaussian_noise(
	windows: np.ndarray,
	noise_std: float = 0.01,
	random_state: int | None = None,
) -> np.ndarray:
	"""Apply element-wise Gaussian noise to time-series windows."""
	if windows.size == 0:
		return windows
	rng = np.random.default_rng(random_state)
	noise = rng.normal(loc=0.0, scale=noise_std, size=windows.shape)
	return (windows + noise).astype(np.float32)


def temporal_mask(
	windows: np.ndarray,
	mask_ratio: float = 0.05,
	random_state: int | None = None,
) -> np.ndarray:
	"""Mask a fraction of timesteps per window by setting them to zero."""
	if windows.size == 0 or mask_ratio <= 0:
		return windows

	rng = np.random.default_rng(random_state)
	augmented = windows.copy()
	n_windows, seq_len, _ = augmented.shape
	n_mask = max(1, int(seq_len * mask_ratio))

	for i in range(n_windows):
		idx = rng.choice(seq_len, size=n_mask, replace=False)
		augmented[i, idx, :] = 0.0

	return augmented.astype(np.float32)


def augment_training_windows(
	X: np.ndarray,
	y: np.ndarray,
	copies: int = 1,
	noise_std: float = 0.01,
	mask_ratio: float = 0.0,
	random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
	"""Create augmented copies of windowed training data.

	Returns original data plus `copies` synthetic variants.
	"""
	if X.size == 0 or copies <= 0:
		return X.astype(np.float32), y.astype(np.float32)

	X_all = [X.astype(np.float32)]
	y_all = [y.astype(np.float32)]

	for i in range(copies):
		seed = random_state + i
		X_aug = add_gaussian_noise(X, noise_std=noise_std, random_state=seed)
		X_aug = temporal_mask(X_aug, mask_ratio=mask_ratio, random_state=seed)
		X_all.append(X_aug)
		y_all.append(y.astype(np.float32))

	return np.concatenate(X_all, axis=0), np.concatenate(y_all, axis=0)

