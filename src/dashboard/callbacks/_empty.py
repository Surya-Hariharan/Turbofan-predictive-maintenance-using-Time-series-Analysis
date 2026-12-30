"""Shared "no data" figure for the dashboard callbacks."""

from __future__ import annotations

import plotly.graph_objects as go

BACKGROUND = "#111111"
NO_VALUE = "–"


def empty_figure(message: str, title: str | None = None) -> go.Figure:
	"""Return a blank chart that states why there is nothing to show."""
	figure = go.Figure()
	figure.update_layout(
		template="plotly_dark",
		paper_bgcolor=BACKGROUND,
		plot_bgcolor=BACKGROUND,
		title=title,
		xaxis={"visible": False},
		yaxis={"visible": False},
	)
	figure.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
	return figure
