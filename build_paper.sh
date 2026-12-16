#!/usr/bin/env bash
# Regenerate every table and figure of the manuscript from results/.
# Usage: ./build_paper.sh [results_dir] [paper_dir]
set -euo pipefail
RES=${1:-results}
PAPER=${2:-../paper}
python run_all.py --config configs/paper.json --report-only --tables-dir "$PAPER/tables"
python make_figures.py --results "$RES" --out "$PAPER/figures"
echo "Tables written to $PAPER/tables, figures to $PAPER/figures."
