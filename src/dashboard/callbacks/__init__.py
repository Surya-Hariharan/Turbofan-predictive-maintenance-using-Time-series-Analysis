"""Dashboard callbacks module."""

from src.dashboard.callbacks.comparison import register_comparison_callbacks
from src.dashboard.callbacks.deep_dive import register_deep_dive_callbacks
from src.dashboard.callbacks.fleet import register_fleet_callbacks
from src.dashboard.callbacks.tsa import register_tsa_callbacks

__all__ = [
	"register_fleet_callbacks",
	"register_deep_dive_callbacks",
	"register_comparison_callbacks",
	"register_tsa_callbacks",
]
