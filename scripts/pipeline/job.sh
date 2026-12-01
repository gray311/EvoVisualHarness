#!/bin/bash
# Run one EvoVisualHarness command on a compute node, logging to $RUN_ROOT/logs/<name>.log.
#
#     sbatch -A "$EVH_SLURM_ACCOUNT" -p "$EVH_SLURM_PARTITION" -N 1 --ntasks-per-node 24 -t 23:59:00 \
#         scripts/pipeline/job.sh bv_a src/pipeline.py config/pipelines/babyvision.yaml --name bv_a
#     sbatch ... scripts/pipeline/job.sh bv_a_test -m inner.cli.run_harness --harness <final> --task babyvision ...
#
# Slurm starts one copy per task; only rank 0 works and the others wait for it (more tasks per node = more memory for the
# parallel rollouts). A name that already has a log is refused, so two submissions of one run cannot write into each
# other. The command runs on a snapshot of src/ taken when the job starts (EVH_SRC), so editing the tree while it runs
# cannot reach it.
set -u
cd "$(dirname "$(readlink -f "$0")")/../.." || exit 2
source config/env.sh
NAME=${1:?usage: job.sh <name> <python args...>}; shift
LOGS="$RUN_ROOT/logs"; mkdir -p "$LOGS"
LOG="$LOGS/${NAME}.log"
DONE="$LOGS/.done_${NAME}"
if [ "${SLURM_PROCID:-0}" != "0" ]; then
    while [ ! -f "$DONE" ]; do sleep 15; done; exit 0
fi
if [ -f "$LOG" ] && [ "${ALLOW_OVERWRITE:-0}" != "1" ]; then
    echo "$LOG exists; pick another name" >&2; touch "$DONE"; exit 5
fi
rm -f "$DONE"; trap 'touch "$DONE"' EXIT
exec > "$LOG" 2>&1
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export EVH_SRC="${TMPDIR:-/tmp}/evh_src_${SLURM_JOB_ID:-$$}"
rm -rf "$EVH_SRC" && cp -r "$PWD/src" "$EVH_SRC" && echo "source snapshot: $EVH_SRC"
export PYTHONPATH="$EVH_SRC${PYTHONPATH:+:$PYTHONPATH}"
echo "host=$(hostname) start=$(date '+%F %T') name=$NAME args=$*"
"$EVH_PYTHON" -u "$@"
rc=$?
echo "end=$(date '+%F %T') rc=$rc"
exit "$rc"
