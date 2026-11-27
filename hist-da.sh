#!/bin/bash
#SBATCH --time=2-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=236511M
#SBATCH --job-name=GPM
#SBATCH --output=logs/hist-da-%N-%j.out
#SBATCH --error=logs/hist-da-%N-%j.err

# Shared helpers (LOG_DIR, OVERWRITE_LOGS, GIT_SYNC, ...); see common.sh
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/common.sh"
require_gpm_env

LOG_FILE="$LOG_DIR/hist-da.csv"
init_log "$LOG_FILE" "num_records,num_bins,beta,gamma,sigma,eps_comp,eps_actual,delta,success_rate,l2,gamma_hue"

EXP_SCRIPT="hist-da.py"

NUM_RECORDS=1000000
REPEAT=1000
DELTA=1e-10

for num_bins in 256 4096 65536; do
    for eps in 0.125 0.25 0.5 1; do
        for beta in 1e-5 1e-4 1e-3 1e-2 1e-1; do
            # Run the python script with the parameters
            
            # get the sqrt of num_bins
            sqrt_num_bins=$(echo "scale=0; sqrt($num_bins)/1" | bc)
            for gamma_factor in 2 20; do
                gamma=$(echo "scale=10; $gamma_factor * $sqrt_num_bins" | bc)
                gamma_hue="${gamma_factor}\sqrt{d}"
                python $EXP_SCRIPT --num_records $NUM_RECORDS --num_bins $num_bins --epsilon $eps --delta $DELTA --beta $beta --gamma $gamma --repeat $REPEAT --gamma_hue "$gamma_hue" >> "$LOG_FILE"
                git_sync "Add histogram results to $LOG_FILE, with num_bins=$num_bins, eps=$eps, beta=$beta, gamma=$gamma." "$LOG_FILE"
            done

            for gamma_factor in 2 20; do
                gamma=$(echo "scale=10; $gamma_factor * $num_bins" | bc)
                gamma_hue="${gamma_factor}d"
                python $EXP_SCRIPT --num_records $NUM_RECORDS --num_bins $num_bins --epsilon $eps --delta $DELTA --beta $beta --gamma $gamma --repeat $REPEAT --gamma_hue "$gamma_hue" >> "$LOG_FILE"
                git_sync "Add histogram results to $LOG_FILE, with num_bins=$num_bins, eps=$eps, beta=$beta, gamma=$gamma." "$LOG_FILE"
            done
        done
    done
done

