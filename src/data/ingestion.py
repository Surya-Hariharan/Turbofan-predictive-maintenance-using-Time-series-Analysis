import pandas as pd


def load_cmapss(file_path: str) -> pd.DataFrame:
	df = pd.read_csv(file_path, sep=r"\s+", header=None)

	# CMAPSS raw files can contain trailing blank columns because of spacing.
	df = df.dropna(axis=1)

	columns = (
		["engine_id", "cycle"]
		+ [f"op_setting_{i}" for i in range(1, 4)]
		+ [f"sensor_{i}" for i in range(1, 22)]
	)

	if len(df.columns) != len(columns):
		raise ValueError(
			f"Unexpected column count: got {len(df.columns)}, expected {len(columns)}"
		)

	df.columns = columns
	return df

