#!/usr/bin/env bash
# One long-input job (scripts/longinput.py): the CPUs run_main.sh asks for (4, with one GPU; rendering 4 CPUs, which the nodes allocate as 8 threads, with 8 processes and no GPU), cached models only.
# Usage (via run_main.sh): sbatch ... slurm/longinput_job.sbatch <env short name> <P> <longinput.py args...>
#   P = 1: run the step once (inside an array, SLURM_ARRAY_TASK_ID is the shard index).
#   P > 1: rendering only; runs P render tasks at the same time on this job's CPUs ("render P t" for t = 0..P-1).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source cluster.env
export HF_HOME HF_HUB_OFFLINE=1 NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export IDEA86_CONFIG="${IDEA86_CONFIG:-configs/main.yaml}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SHORT="$1"; P="$2"; shift 2
echo "requested CPUs per task: ${SLURM_CPUS_PER_TASK:-unset}; GPUs: ${SLURM_GPUS_ON_NODE:-${SLURM_JOB_GPUS:-unset}}; wall time limit: $(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null || echo unknown)"
echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname) env=env-$SHORT smoke=${LONGINPUT_SMOKE:-0} args=$*"
MV="MODULES_${SHORT}"; MODS="${!MV:-${MODULES:-}}"
[ -z "$MODS" ] || module load $MODS
source "$ENV_ROOT/env-$SHORT/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
start=$(date +%s)
if [ "$P" -eq 1 ]; then
  python scripts/longinput.py "$@"
else
  for t in $(seq 0 $((P - 1))); do
    python scripts/longinput.py render "$P" "$t" > "logs/longinput_render_${SLURM_JOB_ID:-local}_$t.out" 2>&1 &
  done
  fail=0
  for j in $(jobs -p); do wait "$j" || fail=1; done
  grep -h "render task" "logs/longinput_render_${SLURM_JOB_ID:-local}"_*.out || true
  [ "$fail" -eq 0 ] || { echo "a render task failed; see logs/longinput_render_${SLURM_JOB_ID:-local}_*.out"; exit 1; }
fi
echo "runtime_seconds=$(( $(date +%s) - start ))"
