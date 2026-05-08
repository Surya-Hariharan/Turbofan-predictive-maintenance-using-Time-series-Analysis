"""Production-grade Plotly Dash dashboard for Turbofan RUL presentation.

ARCHITECTURE:
- app.py: Main app initialization and callback registration
- layout.py: UI components and tab builders
- callbacks/: Modular callback functions organized by feature
  - fleet.py: Fleet-level overview KPIs and visualizations
  - deep_dive.py: Single-engine deep diagnostics
  - comparison.py: Model comparison and ranking
  - tsa.py: Time series analysis and stationarity tests
- utils.py: Data loading utilities
"""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dotenv import load_dotenv

load_dotenv()

from src.dashboard.callbacks import (
	register_comparison_callbacks,
	register_deep_dive_callbacks,
	register_fleet_callbacks,
	register_tsa_callbacks,
)
from src.dashboard.layout import build_app_layout


# Initialize Dash app
app = dash.Dash(
	__name__,
	external_stylesheets=[dbc.themes.CYBORG],
	title="Turbofan Predictive Maintenance Dashboard",
	suppress_callback_exceptions=True,
)

# Set layout
app.layout = build_app_layout()

# Register all callbacks
register_fleet_callbacks(app)
register_deep_dive_callbacks(app)
register_comparison_callbacks(app)
register_tsa_callbacks(app)

if __name__ == "__main__":
	app.run_server(debug=False, host="0.0.0.0", port=8050)
