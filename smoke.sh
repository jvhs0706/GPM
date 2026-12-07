#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=GPM-smoke
#SBATCH --output=logs/smoke-%N-%j.out
#SBATCH --error=logs/smoke-%N-%j.err

# Smoke test: runs a few configurations of every experiment family with few
# repetitions, to check the whole pipeline (environment, data, model weights,
# GPU, logging, table generation) before launching the full runs with run.sh.
#
# Usage:  ./smoke.sh            (or: sbatch -p <partition> smoke.sh)
#
# Results go to logs-smoke/ and tables-smoke/ (override with LOG_DIR / TABLE_DIR),
# so the committed logs are never touched. SMOKE_REPEAT sets the number of
# repetitions (default: 10). Requires Step 2 of the README (data + weights).

export LOG_DIR="${LOG_DIR:-logs-smoke}"
export PLOT_DIR="${PLOT_DIR:-plots-smoke}"
export TABLE_DIR="${TABLE_DIR:-tables-smoke}"
export OVERWRITE_LOGS="${OVERWRITE_LOGS:-1}"
export GIT_SYNC=0

source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/common.sh"
require_gpm_env

REPEAT="${SMOKE_REPEAT:-10}"
DELTA=1e-10
BATCH_SIZE=128
START=$SECONDS

step() { echo "[$((SECONDS - START))s] $*" >&2; }

# --- Fig. 7: DP-hist distinguishing attack (d = 256) ---------------------------
step "hist-da (Fig. 7)"
LOG_FILE="$LOG_DIR/hist-da.csv"
init_log "$LOG_FILE" "num_records,num_bins,beta,gamma,sigma,eps_comp,eps_actual,delta,success_rate,l2,gamma_hue"
for eps in 0.125 1; do
    for beta in 1e-5 1e-1; do
        python hist-da.py --num_records 1000000 --num_bins 256 --epsilon $eps --delta $DELTA --beta $beta --gamma 32 --repeat $REPEAT --gamma_hue "2\sqrt{d}" >> "$LOG_FILE"
    done
done

# --- Fig. 8: MNIST DP-SGD attack -------------------------------------------------
step "mnist-da (Fig. 8)"
LOG_FILE="$LOG_DIR/mnist-da-beta-by-2.csv"
init_log "$LOG_FILE" "dataset,model,num_params,converged,acc,batch_size,clip_norm,beta,gamma,sigma,eps_comp,eps_actual,delta,success_rate"
for beta in 0.0000076293945312500 0.0009765625; do   # 2^-17 and 2^-10
    python mnist-da.py --batch_size $BATCH_SIZE --epsilon 1 --delta $DELTA --beta $beta --gamma_factor 2 --clip_norm 4 --pretrained --repeat $REPEAT >> "$LOG_FILE"
    python mnist-da.py --batch_size $BATCH_SIZE --epsilon 1 --delta $DELTA --beta $beta --gamma_factor 2 --clip_norm 4 --repeat $REPEAT >> "$LOG_FILE"
done

# --- Table 2: CIFAR-10 DP-SGD attack (MobileNetV2, the smallest model) -----------
step "cifar10-da (Table 2)"
LOG_FILE="$LOG_DIR/cifar10-da.csv"
init_log "$LOG_FILE" "dataset,model,num_params,converged,acc,batch_size,clip_norm,beta,gamma,sigma,eps_comp,eps_actual,delta,success_rate"
python cifar10-da.py --model mobilenet_v2 --batch_size $BATCH_SIZE --epsilon 1 --delta $DELTA --beta 1e-5 --clip_norm 4 --pretrained --repeat $REPEAT >> "$LOG_FILE"
python cifar10-da.py --model mobilenet_v2 --batch_size $BATCH_SIZE --epsilon 1 --delta $DELTA --beta 1e-5 --clip_norm 4 --repeat $REPEAT >> "$LOG_FILE"

# --- Table 3: gradient norms ---------------------------------------------------------
step "gm (Table 3)"
LOG_FILE="$LOG_DIR/gm.csv"
init_log "$LOG_FILE" "dataset,model,pretrained,l2_mean,l2_median,l2_diff_mean,l2_diff_median"
python mnist-gm.py --repeat $REPEAT >> "$LOG_FILE"
python mnist-gm.py --pretrained --repeat $REPEAT >> "$LOG_FILE"
python cifar10-gm.py --model mobilenet_v2 --repeat $REPEAT >> "$LOG_FILE"
python cifar10-gm.py --model mobilenet_v2 --pretrained --repeat $REPEAT >> "$LOG_FILE"

# --- Table 4: l2 error of GM vs. GPM -------------------------------------------------
step "hist-l2 (Table 4)"
LOG_FILE="$LOG_DIR/l2.csv"
init_log "$LOG_FILE" "dim,beta,gamma,sigma,eps,delta,expect,gm,gpm"
for eps in 0.125 1; do
    python hist-l2.py --num_records 1000000 --num_bins 256 --epsilon $eps --delta $DELTA --beta 1e-4 --repeat $REPEAT >> "$LOG_FILE"
done

# --- Fig. 9: noise sampling time (CUDA and CPU) --------------------------------------
step "hist-rt (Fig. 9)"
for dev in cuda cpu; do
    if [ "$dev" = cuda ]; then LOG_FILE="$LOG_DIR/hist-rt.csv"; DEVICE=cuda:0; else LOG_FILE="$LOG_DIR/hist-rt-cpu.csv"; DEVICE=cpu; fi
    init_log "$LOG_FILE" "num_records,num_bins,beta,gamma,sigma,eps_comp,eps_actual,delta,mech,rt"
    python hist-rt.py --num_records 114514 --num_bins 256 --epsilon 1 --delta $DELTA --beta 1e-5 --repeat $REPEAT --device $DEVICE >> "$LOG_FILE"
    python hist-rt.py --num_records 114514 --num_bins 256 --epsilon 1 --delta $DELTA --beta 1e-5 --repeat $REPEAT --gpm --device $DEVICE >> "$LOG_FILE"
done

# --- Tables from the smoke logs (partial tables are expected) ----------------------
step "make-tables"
python make-tables.py

# --- Check that every run produced its CSV row ---------------------------------------
# A failed Python run appends nothing to its log, so row counts catch silent failures.
step "checking logs"
FAILED=0
for spec in hist-da:4 mnist-da-beta-by-2:4 cifar10-da:2 gm:4 l2:2 hist-rt:2 hist-rt-cpu:2; do
    name="${spec%%:*}"; expected="${spec##*:}"
    rows=$(( $(wc -l < "$LOG_DIR/$name.csv") - 1 ))
    if [ "$rows" -eq "$expected" ]; then
        echo "  OK    $name.csv ($rows/$expected rows)"
    else
        echo "  FAIL  $name.csv ($rows/$expected rows; see stderr above)"
        FAILED=1
    fi
done

echo
echo "Expected (approximately): success_rate close to 1.0 for beta = 1e-5 in hist-da.csv,"
echo "mnist-da-beta-by-2.csv (not converged) and cifar10-da.csv; GM and GPM l2 errors in"
echo "l2.csv close to 'expect'. With only $REPEAT repetitions, some noise is normal."
echo "Total time: $((SECONDS - START))s"
if [ "$FAILED" -ne 0 ]; then
    echo "SMOKE TEST FAILED" >&2
    exit 1
fi
echo "SMOKE TEST PASSED"
