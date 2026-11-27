#!/bin/bash
#SBATCH --time=2-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=236511M
#SBATCH --job-name=GPM
#SBATCH --output=logs/gm-%N-%j.out
#SBATCH --error=logs/gm-%N-%j.err

# Shared helpers (LOG_DIR, OVERWRITE_LOGS, GIT_SYNC, ...); see common.sh
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/common.sh"
require_gpm_env

LOG_FILE="$LOG_DIR/gm.csv"
init_log "$LOG_FILE" "dataset,model,pretrained,l2_mean,l2_median,l2_diff_mean,l2_diff_median"

python mnist-gm.py >> "$LOG_FILE"
python mnist-gm.py --pretrained >> "$LOG_FILE"
for model in "vgg19_bn" "resnet50" "mobilenet_v2"; do 
    python cifar10-gm.py --model $model >> "$LOG_FILE"
    python cifar10-gm.py --model $model --pretrained >> "$LOG_FILE"
done

git_sync "Add results to $LOG_FILE" "$LOG_FILE"
# End of script