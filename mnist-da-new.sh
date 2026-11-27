#!/bin/bash
#SBATCH --time=2-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=236511M
#SBATCH --job-name=GPM
#SBATCH --output=logs/mnist-da-%N-%j.out
#SBATCH --error=logs/mnist-da-%N-%j.err

# Shared helpers (LOG_DIR, OVERWRITE_LOGS, GIT_SYNC, ...); see common.sh
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/common.sh"
require_gpm_env

LOG_FILE="$LOG_DIR/mnist-da-beta-by-2.csv"
init_log "$LOG_FILE" "dataset,model,num_params,converged,acc,batch_size,clip_norm,beta,gamma,sigma,eps_comp,eps_actual,delta,success_rate"

EXP_SCRIPT="mnist-da.py"

REPEAT=100
DELTA=1e-10
BATCH_SIZE=128

for eps in 0.125 0.25 0.5 1; do
    for exp_beta in $(seq 17 -1 10); do
        beta=$(echo "scale=20; 2^(-$exp_beta)" | bc -l)
        for clip_norm in 4 8; do
            for gamma_factor in 2 20 200; do
                python $EXP_SCRIPT --batch_size $BATCH_SIZE --epsilon $eps --delta $DELTA --beta $beta --gamma_factor $gamma_factor --clip_norm $clip_norm --pretrained --repeat $REPEAT >> "$LOG_FILE"
                python $EXP_SCRIPT --batch_size $BATCH_SIZE --epsilon $eps --delta $DELTA --beta $beta --gamma_factor $gamma_factor --clip_norm $clip_norm --repeat $REPEAT >> "$LOG_FILE"
                git_sync "Add mnist results to $LOG_FILE, with eps=$eps, beta=$beta, clip_norm=$clip_norm, gamma_factor=$gamma_factor" "$LOG_FILE"
            done
        done
    done
done

git_sync "Add mnist results to $LOG_FILE" "$LOG_FILE"
