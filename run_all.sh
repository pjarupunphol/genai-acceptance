#!/usr/bin/env bash
# Reproduce every reported result, in order. Outputs are written to output/.
# Works whether the scripts sit in src/ or in the same directory as the data.
set -e
cd "$(dirname "$0")"
if [ -f src/00_prepare_data.py ]; then D=src; else D=.; fi
python "$D/00_prepare_data.py"
python "$D/01_measurement_structural.py"
python "$D/02_sensitivity.py"
python "$D/03_association_rules.py"
python "$D/04_figures.py"
echo "Done. See output/ for tables, JSON results and figures."
