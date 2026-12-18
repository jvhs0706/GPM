# [ACM SIGMOD 2026 Best Paper] GPM: The Gaussian Pancake Mechanism for Planting Undetectable Backdoors in Differential Privacy

Welcome to the official implementation of [GPM](https://arxiv.org/abs/2509.23834).

The repository contains the code, the experiment and plotting scripts, the Conda environment, and our own raw logs (`logs/*.csv`) and figures (`plots/`) for comparison.

## Requirements

**Hardware.**
- An **NVIDIA GPU with CUDA** is required for all experiments except the CPU timing run (`hist-rt-cpu.sh`). The paper's results were produced on an NVIDIA A40 (48 GB). The artifact has also been reproduced on NVIDIA A100 and RTX A6000 GPUs.
- The `#SBATCH` headers request 1 GPU, 32 CPU cores and ~231 GB RAM per job. That matches our cluster nodes and is not a hard minimum. You can override it (see [Running on SLURM](#running-on-slurm)).

**Software.**
- Linux, [Conda](https://docs.conda.io/) (Anaconda or Miniconda).
- System tools: `bc`, `jq`, `git`, `wget`, `unzip`.
- All Python dependencies, including SageMath for discrete Gaussian sampling, are installed through `env-start.yaml`.

**Expected runtimes** (one A100 or RTX A6000 GPU per job, measured by the ARI reviewers). The full runs are long: the CIFAR-10 attacks (Table 2) and the Fig. 7 grid at 1000 repetitions take the longest. Run the [smoke test](#step-2b-optional-recommended-smoke-test) first.

| Script | Paper item | Runtime |
|---|---|---|
| `smoke.sh` | all (reduced) | ~10 min |
| `hist-da.sh` | Fig. 7 | ~4.5 h |
| `mnist-da-new.sh` | Fig. 8 | ~9.5 h |
| `cifar10-da.sh` | Table 2 | ~22 h |
| `gm.sh` | Table 3 | ~1.2 h |
| `hist-l2.sh` | Table 4 | short (not separately timed) |
| `hist-rt.sh` | Fig. 9 (CUDA) | ~15 min |
| `hist-rt-cpu.sh` | Fig. 9 (CPU) | ~35 min |
| **`run.sh` (all)** | | **~22 h in parallel, ~38 h sequentially** |

## Reproduction Instructions

### Step 0: Clone This Repository

```bash
git clone --recurse-submodules https://github.com/jvhs0706/GPM.git GPM-reproduction
cd GPM-reproduction
```

By default the scripts **do not** run any `git` commands. If you want every finished configuration committed and pushed automatically (`GIT_SYNC=1`, see [Configuration](#configuration)), clone **your own fork** instead, so that nothing is pushed to this repository. (A star is appreciated.)

### Step 1: Set Up the Environment

Create and activate the Conda environment:

```bash
conda env create --file env-start.yaml && conda activate GPM_ENV
```

### Step 2: Prepare Data and Models

```bash
chmod +x *.sh cifar10_models/*.sh && ./cifar10_models/download_weights.sh
python -c "from mnist import MNISTData; MNISTData().train_dataloader(); MNISTData().val_dataloader()"
python -c "from cifar10_dataset.data import CIFAR10Data as C; C().train_dataloader(); C().val_dataloader()"
```

The installer verifies the checkpoints and downloads any required archive parts from a [pinned Hugging Face revision](https://huggingface.co/jvhs0706/GPM/tree/15d6faa21348b3d726b3795f1c4c8029fdbb65e6). The archive includes the MNIST LeNet-5 checkpoint and the VGG19, ResNet50, and MobileNetV2 checkpoints used for the CIFAR-10 experiments in Tables 2 and 3. For offline installation, place `gpm-pretrained-weights.zip` or all five archive parts in the repository root before running the installer.

The two Python commands download the MNIST and CIFAR-10 datasets before the experiments. The CIFAR-10 dataset (~170 MB) is saved to `cifar10_dataset/data/`. The download server can be slow (it took ~20 min in one of our runs). Doing it here keeps the download out of the experiment timings.

### Step 2b (Optional, Recommended): Smoke Test

Before launching the full runs, check the whole pipeline (environment, data, model weights, GPU, logging, table generation) in **about 10 minutes**:

```bash
./smoke.sh                      # or: sbatch -p <partition> smoke.sh
```

`smoke.sh` runs a few configurations of every experiment family (Figs. 7–9, Tables 2–4) with 10 repetitions (`SMOKE_REPEAT=<n>` to change). It writes to `logs-smoke/` and `tables-smoke/`, so the committed logs are never touched. At the end it checks that every run wrote its CSV row and prints `SMOKE TEST PASSED` or `SMOKE TEST FAILED`. On one RTX A6000, with the data from Step 2 already downloaded, it took ~8–9 min. With only 10 repetitions, success rates are noisy, so use the smoke test to check that everything runs, not to compare numbers.

### Step 3: Run the Experiments

From the repository root (where this `README.md` is located):

```bash
./run.sh                    # SLURM: submits one job per experiment; otherwise runs them sequentially
```

#### Running on SLURM

Arguments to `run.sh` are forwarded to every `sbatch` call and override the `#SBATCH` directives in the scripts. For example:

```bash
./run.sh -p <partition>
./run.sh -p <partition> --mem=64G --cpus-per-task=8 --time=1-00:00:00
```

`sbatch` also reads the standard `SBATCH_PARTITION` / `SBATCH_ACCOUNT` environment variables. To run everything locally even when `sbatch` exists, use `LOCAL=1 ./run.sh`. Each script can also be run by itself, e.g. `./hist-da.sh` or `sbatch -p <partition> hist-da.sh`.

#### Timing experiments (Fig. 9)

`hist-rt.sh` and `hist-rt-cpu.sh` measure wall-clock noise-sampling times, which are **very sensitive to machine load**. Run them **on an otherwise idle node** (e.g. `sbatch -p <partition> --exclusive hist-rt.sh`), not alongside the other experiments. On an idle node, GPM takes roughly 1.5–2.5x as long as GM, which is the "0.5–1.5x slowdown" reported in the paper. The ARI reviewers measured ~2x on an idle node but 4.6–8x on a busy one.

#### Configuration

All scripts read these optional environment variables (see `common.sh`):

| Variable | Default | Meaning |
|---|---|---|
| `LOG_DIR` | `logs` | Where CSV logs are written (and read by `plot.sh`). |
| `PLOT_DIR` | `plots` | Where figures are written. |
| `TABLE_DIR` | `tables` | Where LaTeX tables are written. |
| `OVERWRITE_LOGS` | `0` | If `0`, an existing log is **renamed** to `<name>.csv.bak-<timestamp>` before a run starts. If `1`, it is deleted. |
| `GIT_SYNC` | `0` | If `1`, `git add/commit/push` the log after every configuration (use only in your own fork). |

For example, to keep our committed logs untouched and compare side by side:

```bash
LOG_DIR=logs-repro PLOT_DIR=plots-repro TABLE_DIR=tables-repro ./run.sh -p <partition>
```

`sbatch` exports the environment by default, so these variables also reach SLURM jobs.

### Step 4: Generate the Figures and Tables

```bash
./plot.sh       # honours LOG_DIR / PLOT_DIR / TABLE_DIR
```

This regenerates all figures into `plots/` and Tables 2–4 into `tables/`:
- `tables/table{2,3,4}.tex` are LaTeX fragments (`booktabs`, `multirow`, `pifont`) that can replace the tables in the paper source.
- `tables/tables.tex` is a standalone document that compiles all three.

`plot.sh` also prints a plain-text preview of each table. To rebuild only the tables, run `python make-tables.py`.

### Step 5: Submit Your Reproduction Report

After completing reproduction, [open a new issue using the Reproduction Report template](https://github.com/jvhs0706/GPM/issues/new?template=reproduction-report.md). Proper attribution will be provided for all submissions.

## Mapping Between Paper and Artifact

| Paper item | Experiment script → Python | Log (`logs/`) | Output |
|---|---|---|---|
| Fig. 1 | – | – | `plot-hclwe.py` → `plots/comparison.png` |
| Fig. 4 | – | – | `plot-intuition.py` → `plots/gpm_density.pdf` |
| Fig. 5 | – | – | `plot-privacy-params.py` → `plots/privacy_bound_gaussian.pdf` |
| Fig. 7 | `hist-da.sh` → `hist-da.py` | `hist-da.csv` | `plot-hist-new.py` → `plots/hist-da-new.pdf` |
| Fig. 8 | `mnist-da-new.sh` → `mnist-da.py` | `mnist-da-beta-by-2.csv` | `plot-mnist-new.py` → `plots/mnist-da-new.pdf` |
| Table 2 | `cifar10-da.sh` → `cifar10-da.py` | `cifar10-da.csv` | `make-tables.py` → `tables/table2.tex` |
| Table 2 note (larger γ, appendix) | `cifar10-da-addl.sh` → `cifar10-da.py` | `cifar10-da-addl*.csv` | – |
| Table 3 | `gm.sh` → `mnist-gm.py`, `cifar10-gm.py` | `gm.csv` (medians) | `make-tables.py` → `tables/table3.tex` |
| Table 4 | `hist-l2.sh` → `hist-l2.py` | `l2.csv` | `make-tables.py` → `tables/table4.tex` |
| Fig. 9 | `hist-rt.sh`, `hist-rt-cpu.sh` → `hist-rt.py` | `hist-rt.csv`, `hist-rt-cpu.csv` | `plot-hist-rt-new.py` → `plots/hist-rt-new.pdf` |

## Running With Other Parameters

Every Python entry point is a standalone CLI that prints one CSV row (see `python <script> --help`). The `.sh` scripts are just loops over these CLIs, so you can either edit the loop values at the top of a `.sh` script or call the Python scripts directly. Examples:

```bash
# DP-hist distinguishing attack with d = 1024 bins, eps* = 0.3, beta = 1e-3, gamma = 50 * sqrt(d)
python hist-da.py --num_records 1000000 --num_bins 1024 --epsilon 0.3 --delta 1e-10 \
                  --beta 1e-3 --gamma 1600 --repeat 1000

# DP-SGD distinguishing attack on CIFAR-10 / ResNet50 after convergence, gamma = 20 * sqrt(d)
python cifar10-da.py --model resnet50 --pretrained --batch_size 128 --epsilon 0.5 --delta 1e-10 \
                     --beta 1e-4 --clip_norm 4 --gamma_to_sqrt_d 20 --repeat 100

# l2 error of GM vs. GPM
python hist-l2.py --num_records 1000000 --num_bins 4096 --epsilon 1 --delta 1e-10 --beta 1e-4 --repeat 1000
```

The covertness guarantee (Theorem 3.4) requires `gamma >= 2 * sqrt(d)`. The scripts reject smaller values.

## Known Discrepancies Between the Paper and the Logs

The ARI reviewers found the following issues. None of them affects any claim of the paper. The published SIGMOD version cannot be changed, so the corrections will be made in an updated version of the [arXiv preprint](https://arxiv.org/abs/2509.23834). Until then, this list is the reference.

- **Number of repetitions (Fig. 7).** Section 7 says all experiments are repeated 100 times unless specified otherwise. The DP-hist distinguishing attacks (Fig. 7, `hist-da.sh`) actually use **1000** repetitions.
- **Table 3 (typos in the paper).** Compared with `logs/gm.csv` (medians):
  - *VGG19:* "‖q(D)‖, converged" (printed 1.4) and "‖q(D)−q(D′)‖, not converged" (printed 13) are swapped. The log gives ≈13 and ≈1.3.
  - *LeNet-5:* "‖q(D)‖, converged" and "‖q(D)−q(D′)‖, not converged" are mixed up. The printed 0.025 is the not-converged gradient *difference*, and the printed difference 0.32 duplicates the not-converged gradient norm. The log gives ≈0.047 and ≈0.024.
  - The remaining cells agree within run-to-run variation. The paper's argument, that the MNIST gradient differences after convergence (~10⁻⁶) are orders of magnitude smaller than those on CIFAR-10, is unaffected.
- **Table 2 log.** An earlier version of `logs/cifar10-da.csv` contained only the "not converged" half of Table 2, because the `--pretrained` runs of a later re-run had failed. It has been replaced with the complete log of a full run (all 144 rows). The paper's Table 2 comes from a separate run of the same script. It differs from the committed log by at most 1 / 2 / 6 percentage points for β = 10⁻⁵ / 10⁻⁴ / 10⁻³.
- **Table 4 (last digits).** A few printed values differ from `logs/l2.csv` in the last digits, e.g. d = 65536, ε* = 0.25, GPM: 6526.8 in the paper vs. 6529.8 in the log.
- **Table 4 (GM row).** The script that originally produced `logs/l2.csv` was not included in the first release. `hist-l2.py` / `hist-l2.sh` now compute all three rows (Expect = σ√d, GM, GPM) with β = 10⁻⁴ and γ = 2√d, in the same CSV format.

## License

This project is released under the [MIT License](LICENSE). The CIFAR-10 model definitions in `cifar10_models/` are third-party code by Huy Phan, also MIT-licensed (see `cifar10_models/LICENSE.txt`).
