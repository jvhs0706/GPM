#!/bin/bash
#SBATCH --time=2-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=236511M
#SBATCH --job-name=GPM
#SBATCH --output=logs/hist-l2-%N-%j.out
#SBATCH --error=logs/hist-l2-%N-%j.err

# l2 errors of GM and GPM on DP-hist (Table 4).

# Shared helpers (LOG_DIR, OVERWRITE_LOGS, GIT_SYNC, ...); see common.sh
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/common.sh"
require_gpm_env

LOG_FILE="$LOG_DIR/l2.csv"
init_log "$LOG_FILE" "dim,beta,gamma,sigma,eps,delta,expect,gm,gpm"

EXP_SCRIPT="hist-l2.py"

NUM_RECORDS=1000000
REPEAT=1000
DELTA=1e-10
BETA=1e-4

for num_bins in 256 4096 65536; do
    for eps in 0.125 0.25 0.5 1; do
        # gamma defaults to 2 * sqrt(num_bins)
        python $EXP_SCRIPT --num_records $NUM_RECORDS --num_bins $num_bins --epsilon $eps --delta $DELTA --beta $BETA --repeat $REPEAT >> "$LOG_FILE"
        git_sync "Add l2 results to $LOG_FILE, with num_bins=$num_bins, eps=$eps." "$LOG_FILE"
    done
done
