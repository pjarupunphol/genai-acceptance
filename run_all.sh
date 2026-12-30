#!/usr/bin/env bash
# Reproduce every reported result, in order. Outputs are written to output/.
set -e
cd "$(dirname "$0")"
python src/00_prepare_data.py
python src/01_measurement_structural.py
python src/02_sensitivity.py
python src/03_association_rules.py
python src/04_figures.py
echo "Done. See output/ for tables, JSON results and figures."
