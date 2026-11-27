#!/bin/bash
# Run all experiments.
#
# Usage:
#   ./run.sh [extra sbatch options...]
#
# If SLURM (sbatch) is available, every experiment is submitted as a separate job
# and any arguments are forwarded to sbatch, overriding the #SBATCH directives in
# the scripts, e.g.
#   ./run.sh -p <partition>
#   ./run.sh -p <partition> --mem=64G --cpus-per-task=8 --time=1-00:00:00
# (sbatch also honours the SBATCH_PARTITION / SBATCH_ACCOUNT environment variables.)
#
# Without SLURM, or with LOCAL=1, the experiments run sequentially on this machine.
#
# See common.sh for LOG_DIR, OVERWRITE_LOGS and GIT_SYNC.

# List of scripts to run
SCRIPTS=(
    "hist-da.sh"
    "mnist-da-new.sh"
    "cifar10-da.sh"
    "gm.sh"
    "hist-l2.sh"
    "hist-rt.sh"
    "hist-rt-cpu.sh"
)

# Verify GPM_ENV conda environment is active
CURRENT_ENV=$(conda info --json | jq -r '.active_prefix_name')
if [[ "$CURRENT_ENV" != "GPM_ENV" ]]; then
    echo "Error: Please activate the GPM_ENV conda environment first." >&2
    exit 1
fi

# SLURM writes job stdout/stderr to logs/
mkdir -p logs

if [[ "${LOCAL:-0}" != "1" ]] && command -v sbatch &> /dev/null; then
    for script in "${SCRIPTS[@]}"; do
        sbatch "$@" "$script"
    done
else
    for script in "${SCRIPTS[@]}"; do
        ./"$script"
    done
fi
