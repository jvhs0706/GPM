#!/bin/bash
#SBATCH --time=2-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=236511M
#SBATCH --job-name=GPM
#SBATCH --output=logs/hist-rt-%N-%j.out
#SBATCH --error=logs/hist-rt-%N-%j.err

# Shared helpers (LOG_DIR, OVERWRITE_LOGS, GIT_SYNC, ...); see common.sh
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/common.sh"
require_gpm_env

LOG_FILE="$LOG_DIR/hist-rt.csv"
init_log "$LOG_FILE" "num_records,num_bins,beta,gamma,sigma,eps_comp,eps_actual,delta,mech,rt"

EXP_SCRIPT="hist-rt.py"
REPEAT=100
DELTA=1e-10
NUM_RECORDS=114514

for num_bins in 256 4096 65536; do
    for eps in 0.125 0.25 0.5 1; do
        for beta in 1e-5 1e-4 1e-3 1e-2 1e-1; do
            # Run the python script with the parameters
            python $EXP_SCRIPT --num_records $NUM_RECORDS --num_bins $num_bins --epsilon $eps --delta $DELTA --beta $beta --repeat $REPEAT --device cuda:0 >> "$LOG_FILE"
            python $EXP_SCRIPT --num_records $NUM_RECORDS --num_bins $num_bins --epsilon $eps --delta $DELTA --beta $beta --repeat $REPEAT --gpm --device cuda:0 >> "$LOG_FILE"
            git_sync "Add histogram noise sampling time results to $LOG_FILE, with $num_bins bins, eps=$eps, beta=$beta." "$LOG_FILE"
        done
    done
done

