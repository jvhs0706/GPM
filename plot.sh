#!/bin/bash
#SBATCH --time=2-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=GPM
#SBATCH --output=logs/plot-%N-%j.out
#SBATCH --error=logs/plot-%N-%j.err

# Reads CSVs from $LOG_DIR (default: logs) and writes figures to $PLOT_DIR
# (default: plots) and LaTeX tables to $TABLE_DIR (default: tables); see common.sh.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/common.sh"
require_gpm_env

python plot-hclwe.py
python plot-intuition.py
python plot-privacy-params.py
python plot-hist-rt-new.py hist-rt hist-rt-cpu
python plot-hist-new.py hist-da
python plot-mnist-new.py mnist-da-beta-by-2

# Tables 2-4 (LaTeX + plain-text preview)
python make-tables.py

git_sync "Add plots and tables" "$PLOT_DIR"/*.png "$PLOT_DIR"/*.pdf "$TABLE_DIR"/*.tex

