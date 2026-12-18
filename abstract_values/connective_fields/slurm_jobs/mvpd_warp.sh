#!/bin/bash
#SBATCH --job-name=cf_mvpd
#SBATCH --account=zne.uzh
#SBATCH --output=/home/gdehol/logs/cf_mvpd_%A_%a.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00

# Multivariate V1 -> target mapping, cross-session transfer with a warped channel axis (mvpd_warp.py).
#
# Usage:
#   sbatch --array=3-30 peaks.sh
#   PARTICIPANT_LABEL=pil01 sbatch peaks.sh
#
# Optional overrides: LAGS (default 1), TARGET_ROI (default IPS0+IPS12+IPS345), SELECTION, REPO

if [ -z "$PARTICIPANT_LABEL" ]; then
    PARTICIPANT_LABEL=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
fi
REPO="${REPO:-$HOME/git/abstract_values}"

. $HOME/init_conda.sh
export PYTHONUNBUFFERED=1
export TMPDIR="/scratch/$USER/tmp/${SLURM_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMPDIR"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
conda run --no-capture-output -n abstract_values python -u -W ignore \
    -m abstract_values.connective_fields.mvpd_warp "$PARTICIPANT_LABEL" \
    --bids-folder /shares/zne.uzh/gdehol/ds-abstractvalue \
    --lags "${LAGS:-1}" --target-roi "${TARGET_ROI:-IPS0+IPS12+IPS345}" --selection "${SELECTION:-null}"
