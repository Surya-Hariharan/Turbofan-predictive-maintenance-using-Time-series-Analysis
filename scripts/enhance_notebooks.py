"""
Notebook Enhancement Script for TSA Project
This script adds missing TSA analysis components to the notebooks.
"""

import json
import sys
from pathlib import Path

# Locate project root
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def load_notebook(filepath):
    """Load a Jupyter notebook as a dictionary."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_notebook(filepath, notebook):
    """Save a Jupyter notebook dictionary to file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f"✓ Saved: {filepath}")


def create_markdown_cell(source):
    """Create a markdown cell."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source if isinstance(source, list) else [source]
    }


def create_code_cell(source, outputs=None):
    """Create a code cell."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs or [],
        "source": source if isinstance(source, list) else [source]
    }


def enhance_notebook_01_constant_sensors():
    """Add constant sensor detection to notebook 01."""
    
    markdown = create_markdown_cell([
        "## 1. Constant Sensor Detection & Removal\n",
        "\n",
        "**Purpose**: Identify sensors with near-zero variance (std < 0.01) that provide no discriminative information.\n",
        "\n",
        "**Why in TSA**: Constant features violate stationarity assumptions and add noise without signal. They must be removed before time series modeling.\n",
        "\n",
        "**Expected**: In FD001, sensors 1, 5, 6, 10, 16, 18, 19 are typically constant."
    ])
    
    code = create_code_cell([
        "# Identify constant sensors (std < 0.01)\n",
        "sensor_cols = [f'sensor_{i}' for i in range(1, 22)]\n",
        "sensor_std = train_df[sensor_cols].std()\n",
        "\n",
        "DROPPED_SENSORS = sensor_std[sensor_std < 0.01].index.tolist()\n",
        "RETAINED_SENSORS = [col for col in sensor_cols if col not in DROPPED_SENSORS]\n",
        "\n",
        "print(f\"Constant sensors (std < 0.01): {DROPPED_SENSORS}\")\n",
        "print(f\"Number of constant sensors: {len(DROPPED_SENSORS)}\")\n",
        "print(f\"Retained sensors: {len(RETAINED_SENSORS)}\")\n",
        "\n",
        "# Display standard deviations\n",
        "print(\"\\nSensor standard deviations:\")\n",
        "print(sensor_std.sort_values())\n",
        "\n",
        "# Save for downstream notebooks\n",
        "import json\n",
        "with open('../data/processed/dropped_sensors.json', 'w') as f:\n",
        "    json.dump({\n",
        "        'dropped': DROPPED_SENSORS,\n",
        "        'retained': RETAINED_SENSORS\n",
        "    }, f, indent=2)\n",
        "\n",
        "print(f\"\\n✓ Saved sensor lists to data/processed/dropped_sensors.json\")"
    ])
    
    return [markdown, code]


def enhance_notebook_01_correlation():
    """Add correlation heatmap to notebook 01."""
    
    markdown = create_markdown_cell([
        "## 2. Sensor Correlation Heatmap\n",
        "\n",
        "**Purpose**: Identify redundant sensors with high correlation (|r| > 0.95) that carry duplicate information.\n",
        "\n",
        "**Why in TSA**: Multicollinearity inflates model variance and creates interpretation issues. Highly correlated sensors can be reduced to a single principal component.\n",
        "\n",
        "**Expected**: Some sensor pairs (e.g., temperature/pressure at adjacent stages) will show r > 0.95."
    ])
    
    code = create_code_cell([
        "import seaborn as sns\n",
        "\n",
        "# Compute Pearson correlation matrix on retained sensors\n",
        "corr_matrix = train_df[RETAINED_SENSORS].corr()\n",
        "\n",
        "# Identify redundant pairs (|r| > 0.95, excluding diagonal)\n",
        "redundant_pairs = []\n",
        "for i in range(len(corr_matrix.columns)):\n",
        "    for j in range(i+1, len(corr_matrix.columns)):\n",
        "        if abs(corr_matrix.iloc[i, j]) > 0.95:\n",
        "            redundant_pairs.append((\n",
        "                corr_matrix.columns[i],\n",
        "                corr_matrix.columns[j],\n",
        "                corr_matrix.iloc[i, j]\n",
        "            ))\n",
        "\n",
        "print(f\"Redundant sensor pairs (|r| > 0.95): {len(redundant_pairs)}\")\n",
        "for s1, s2, r in redundant_pairs:\n",
        "    print(f\"  {s1} <-> {s2}: r = {r:.4f}\")\n",
        "\n",
        "# Plot correlation heatmap\n",
        "plt.figure(figsize=(14, 12))\n",
        "sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,\n",
        "            cbar_kws={'label': 'Pearson Correlation'},\n",
        "            square=True, linewidths=0.5)\n",
        "plt.title('Sensor Correlation Matrix (Retained Sensors Only)', fontsize=14, fontweight='bold')\n",
        "plt.tight_layout()\n",
        "plt.show()\n",
        "\n",
        "# Annotate redundant pairs in a separate smaller heatmap\n",
        "if len(redundant_pairs) > 0:\n",
        "    redundant_sensors = list(set([s for pair in redundant_pairs for s in pair[:2]]))\n",
        "    plt.figure(figsize=(8, 6))\n",
        "    sns.heatmap(corr_matrix.loc[redundant_sensors, redundant_sensors],\n",
        "                annot=True, fmt='.3f', cmap='RdYlGn', center=0, square=True)\n",
        "    plt.title('Redundant Sensor Pairs (|r| > 0.95)', fontsize=12, fontweight='bold')\n",
        "    plt.tight_layout()\n",
        "    plt.show()"
    ])
    
    return [markdown, code]


def enhance_notebook_01_stationarity():
    """Add stationarity battery to notebook 01."""
    
    markdown = create_markdown_cell([
        "## 3. Stationarity Battery (ADF + KPSS + Phillips-Perron)\n",
        "\n",
        "**Purpose**: Test each sensor for stationarity using three complementary tests:\n",
        "- **ADF (Augmented Dickey-Fuller)**: H0 = unit root (non-stationary)\n",
        "- **KPSS**: H0 = stationary\n",
        "- **Phillips-Perron**: H0 = unit root (robust to heteroskedasticity)\n",
        "\n",
        "**Why in TSA**: Non-stationary series violate ARIMA assumptions and require differencing. This battery identifies which sensors need preprocessing.\n",
        "\n",
        "**Expected**: Most sensors will be non-stationary (trending with engine degradation). needs_differencing = True if ADF p > 0.05 OR KPSS p < 0.05."
    ])
    
    code = create_code_cell([
        "from statsmodels.tsa.stattools import adfuller, kpss\n",
        "from arch.unitroot import PhillipsPerron\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "\n",
        "# Run stationarity tests on retained sensors\n",
        "stationarity_results = []\n",
        "\n",
        "for sensor in RETAINED_SENSORS:\n",
        "    series = train_df[sensor].dropna()\n",
        "    \n",
        "    # ADF test\n",
        "    adf_result = adfuller(series, autolag='AIC')\n",
        "    adf_pvalue = adf_result[1]\n",
        "    \n",
        "    # KPSS test\n",
        "    kpss_result = kpss(series, regression='c', nlags='auto')\n",
        "    kpss_pvalue = kpss_result[1]\n",
        "    \n",
        "    # Phillips-Perron test\n",
        "    pp_result = PhillipsPerron(series)\n",
        "    pp_pvalue = pp_result.pvalue\n",
        "    \n",
        "    # Decision: needs differencing if ADF suggests unit root OR KPSS rejects stationarity\n",
        "    needs_diff = (adf_pvalue > 0.05) or (kpss_pvalue < 0.05)\n",
        "    \n",
        "    stationarity_results.append({\n",
        "        'sensor': sensor,\n",
        "        'adf_pvalue': adf_pvalue,\n",
        "        'kpss_pvalue': kpss_pvalue,\n",
        "        'pp_pvalue': pp_pvalue,\n",
        "        'needs_differencing': needs_diff\n",
        "    })\n",
        "\n",
        "# Build summary DataFrame\n",
        "stationarity_df = pd.DataFrame(stationarity_results)\n",
        "print(\"Stationarity Test Summary:\")\n",
        "print(\"=\"*80)\n",
        "print(stationarity_df.to_string(index=False))\n",
        "print(\"\\n\" + \"=\"*80)\n",
        "print(f\"Sensors requiring differencing: {stationarity_df['needs_differencing'].sum()} / {len(RETAINED_SENSORS)}\")\n",
        "\n",
        "# Save results\n",
        "stationarity_df.to_csv('../data/processed/stationarity_tests.csv', index=False)\n",
        "print(\"\\n✓ Saved stationarity results to data/processed/stationarity_tests.csv\")"
    ])
    
    return [markdown, code]


def main():
    """Main enhancement workflow."""
    print("="*80)
    print("NOTEBOOK ENHANCEMENT SCRIPT - TSA PROJECT")
    print("="*80)
    
    # Ensure processed directory exists
    processed_dir = REPO_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Ensured {processed_dir} exists\n")
    
    # Load notebook 01
    nb01_path = NOTEBOOKS_DIR / "01_eda.ipynb"
    nb01 = load_notebook(nb01_path)
    print(f"✓ Loaded {nb01_path} ({len(nb01['cells'])} cells)\n")
    
    # Insert new cells after cell 3 (data summary)
    insertion_point = 4  # After cell 3 (0-indexed becomes 4)
    
    print("Adding new analysis sections:")
    
    # 1. Constant sensors
    new_cells_const = enhance_notebook_01_constant_sensors()
    nb01['cells'][insertion_point:insertion_point] = new_cells_const
    insertion_point += len(new_cells_const)
    print(f"  ✓ Constant sensor detection ({len(new_cells_const)} cells)")
    
    # 2. Correlation heatmap
    new_cells_corr = enhance_notebook_01_correlation()
    nb01['cells'][insertion_point:insertion_point] = new_cells_corr
    insertion_point += len(new_cells_corr)
    print(f"  ✓ Correlation heatmap ({len(new_cells_corr)} cells)")
    
    # 3. Stationarity battery
    new_cells_stat = enhance_notebook_01_stationarity()
    nb01['cells'][insertion_point:insertion_point] = new_cells_stat
    insertion_point += len(new_cells_stat)
    print(f"  ✓ Stationarity battery ({len(new_cells_stat)} cells)")
    
    # Save enhanced notebook
    save_notebook(nb01_path, nb01)
    print(f"\n{'='*80}")
    print(f"SUCCESS: Added {insertion_point - 4} cells to notebook 01")
    print(f"Total cells now: {len(nb01['cells'])}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
