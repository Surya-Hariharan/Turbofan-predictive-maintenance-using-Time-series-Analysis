#!/bin/bash

set -e

echo "Setting up project..."

python -m pip install -r requirements.txt
python scripts/download_data.py
python src/data/verify_data.py

echo "Setup complete"
