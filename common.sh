#!/bin/bash
# Shared helpers sourced by all experiment / plotting scripts.
#
# Environment variables (all optional):
#   LOG_DIR        Directory for CSV logs (default: logs).
#   PLOT_DIR       Directory for generated figures (default: plots).
#   TABLE_DIR      Directory for generated LaTeX tables (default: tables).
#   OVERWRITE_LOGS If 1, an existing CSV log is deleted before a run starts.
#                  Otherwise (default) it is renamed to <name>.csv.bak-<timestamp>.
#   GIT_SYNC       If 1, `git add/commit/push` the log after every configuration
#                  (the original behaviour, only useful in your own fork).
#                  Default: 0 (no git operations at all).

export LOG_DIR="${LOG_DIR:-logs}"
export PLOT_DIR="${PLOT_DIR:-plots}"
export TABLE_DIR="${TABLE_DIR:-tables}"
OVERWRITE_LOGS="${OVERWRITE_LOGS:-0}"
GIT_SYNC="${GIT_SYNC:-0}"

mkdir -p "$LOG_DIR" "$PLOT_DIR"

# Abort unless the GPM_ENV conda environment is active.
require_gpm_env() {
    local current_env
    current_env=$(conda info --json | jq -r '.active_prefix_name')
    if [ "$current_env" != "GPM_ENV" ]; then
        echo "Please activate the GPM_ENV conda environment before running this script." >&2
        exit 1
    fi
}

# init_log <file> <csv header>
# Backs up (or, with OVERWRITE_LOGS=1, deletes) an existing log and writes the header.
init_log() {
    local file="$1" header="$2"
    if [ -f "$file" ]; then
        if [ "$OVERWRITE_LOGS" = "1" ]; then
            rm -f "$file"
        else
            local backup="${file}.bak-$(date +%Y%m%d-%H%M%S)"
            mv "$file" "$backup"
            echo "Existing $file moved to $backup" >&2
        fi
    fi
    echo "$header" > "$file"
}

# git_sync <commit message> <files...>
# Commits and pushes the given files only if GIT_SYNC=1.
git_sync() {
    if [ "$GIT_SYNC" != "1" ]; then
        return 0
    fi
    local msg="$1"
    shift
    git add "$@" && git commit -m "$msg" && git push
}
