#!/usr/bin/env bash
# One long-input job (scripts/longinput.py): GPU steps one GPU and 4 CPUs; rendering, collect, prompts and analyze CPU-only on the CPU
# partition; cached models only.
# Usage (via run_main.sh): sbatch ... slurm/longinput_job.sbatch <env short name> <P> <longinput.py args...>
#   P = 1: run the step once (inside an array, SLURM_ARRAY_TASK_ID is the shard index).
#   P > 1, "render": P render tasks at the same time on this job's CPUs ("render P t" for t = 0..P-1).
#   "render <n> <t,t,...>": the listed shards of the n-shard split ("render n t" for each listed t; the list has P entries), so
#          several jobs can share one split without changing it (decisions log, 13 December 2026, memory and time).
#   Before every render process, scripts/longinput_renderguard.py trim removes a half-written last line of its shard file (a process
#   killed while writing can leave one); before render-collect, longinput_renderguard.py check requires every text exactly once.
#   P > 1, "compress <which> P": P compress processes at the same time on this job's one GPU; process t runs exactly what array task t
#          runs ("compress <which> P" with SLURM_ARRAY_TASK_ID=t), so the per-text call, seeds and output files are the same.
#   P > 1, "packcheck SC@<rate>" (smoke items only): the array way (tasks one after another) and the packed way, each in its own copy
#          of the code under runs/_packcheck_<job>/, then scripts/longinput_packcheck.py compares the outputs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source cluster.env
export HF_HOME HF_HUB_OFFLINE=1 NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export IDEA86_CONFIG="${IDEA86_CONFIG:-configs/main.yaml}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SHORT="$1"; P="$2"; shift 2
LIMIT=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null || echo unknown)
echo "requested CPUs per task: ${SLURM_CPUS_PER_TASK:-unset}; GPUs: ${SLURM_GPUS_ON_NODE:-${SLURM_JOB_GPUS:-unset}}; wall time limit: $LIMIT"
echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname) env=env-$SHORT smoke=${LONGINPUT_SMOKE:-0} P=$P args=$*"
MV="MODULES_${SHORT}"; MODS="${!MV:-${MODULES:-}}"
[ -z "$MODS" ] || module load $MODS
source "$ENV_ROOT/env-$SHORT/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "no GPU in this job"
LOGDIR="$PWD/logs"; ID="${SLURM_JOB_ID:-local}"
if [ "${LONGINPUT_SMOKE:-0}" = 1 ]; then RDIR=runs/LONGINPUT_SMOKE/render; else RDIR=runs/LONGINPUT/render; fi
start=$(date +%s)

packed_compress() {  # packed_compress <code dir> <P> <which> <log tag>: P processes of "compress <which> P", process t as array task t
  local dir="$1" n="$2" which="$3" tag="$4" fail=0 pids=() t p
  for t in $(seq 0 $((n - 1))); do
    ( cd "$dir" && SLURM_ARRAY_TASK_ID=$t exec python scripts/longinput.py compress "$which" "$n" ) > "$LOGDIR/longinput_${tag}_${ID}_$t.out" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  grep -h "texts compressed" "$LOGDIR/longinput_${tag}_${ID}"_*.out || true
  [ "$fail" -eq 0 ] || echo "a compress process failed; see logs/longinput_${tag}_${ID}_*.out"
  return "$fail"
}

packcheck() {  # packcheck <P> <SC@rate>
  local n="$1" which="$2" base m t root jobs="runs/LONGINPUT_SMOKE/compress/jobs_SC.jsonl"
  [ "${LONGINPUT_SMOKE:-0}" = 1 ] || { echo "packcheck runs on the smoke items only (LONGINPUT_SMOKE=1)"; exit 1; }
  case "$which" in SC@*) ;; *) echo "packcheck is for Selective Context (SC@<rate>) only"; exit 1 ;; esac
  [ -s "$jobs" ] || { echo "$jobs missing: the smoke collect step must run first"; exit 1; }
  base="$PWD/runs/_packcheck_$ID"
  [ ! -e "$base" ] || { echo "$base exists"; exit 1; }
  for m in array packed; do
    mkdir -p "$base/$m/runs/LONGINPUT_SMOKE/compress"
    cp -r scripts src configs prereg "$base/$m/"
    cp "$jobs" "$base/$m/runs/LONGINPUT_SMOKE/compress/"
    root=$(cd "$base/$m" && PYTHONPATH="$base/$m/src" python -c "import idea86.config as C; print(C.ROOT)")
    [ "$root" = "$(realpath "$base/$m")" ] || { echo "the copy in $base/$m imports the package from $root, not from itself"; exit 1; }
  done
  echo "array way: $n tasks one after another"
  for t in $(seq 0 $((n - 1))); do
    ( cd "$base/array" && export PYTHONPATH="$base/array/src" SLURM_ARRAY_TASK_ID=$t && exec python scripts/longinput.py compress "$which" "$n" ) \
      > "$LOGDIR/longinput_packcheck_array_${ID}_$t.out" 2>&1 || { echo "array task $t failed; see logs/longinput_packcheck_array_${ID}_$t.out"; exit 1; }
  done
  echo "packed way: $n processes at the same time"
  ( export PYTHONPATH="$base/packed/src"; packed_compress "$base/packed" "$n" "$which" packcheck_packed ) || exit 1
  python scripts/longinput_packcheck.py "$base/array/runs/LONGINPUT_SMOKE/compress/SC" "$base/packed/runs/LONGINPUT_SMOKE/compress/SC" "$n" "${which#SC@}"
  rm -rf "$base"
}

if [ "${1:-}" = packcheck ]; then
  [ "$P" -gt 1 ] || { echo "packcheck needs P > 1"; exit 1; }
  packcheck "$P" "${2:?SC@rate}"
elif [ "$P" -eq 1 ]; then
  if [ "${1:-}" = render-collect ]; then
    python scripts/longinput_renderguard.py check "$RDIR" "${LI_RENDER_SHARDS:-32}" || exit 1
  fi
  python scripts/longinput.py "$@"
elif [ "${1:-}" = render ]; then
  if [ $# -eq 3 ]; then N="$2"; IFS=, read -r -a TS <<< "$3"; else N="$P"; TS=($(seq 0 $((P - 1)))); fi
  [ "${#TS[@]}" -eq "$P" ] || { echo "render: ${#TS[@]} shards listed for $P CPUs"; exit 1; }
  for t in "${TS[@]}"; do
    [[ "$t" =~ ^[0-9]+$ ]] && [ "$t" -lt "$N" ] || { echo "render: shard '$t' is not in 0..$((N - 1))"; exit 1; }
  done
  echo "render: shards ${TS[*]} of the $N-shard split"
  for t in "${TS[@]}"; do
    python scripts/longinput_renderguard.py trim "$RDIR/shards/shard_$(printf %03d "$t").jsonl" || exit 1
  done
  for t in "${TS[@]}"; do
    python scripts/longinput.py render "$N" "$t" > "logs/longinput_render_${ID}_$t.out" 2>&1 &
  done
  fail=0
  for j in $(jobs -p); do wait "$j" || fail=1; done
  grep -h "render task" "logs/longinput_render_${ID}"_*.out || true
  [ "$fail" -eq 0 ] || { echo "a render task failed; see logs/longinput_render_${ID}_*.out"; exit 1; }
elif [ "${1:-}" = compress ]; then
  [ $# -eq 3 ] && [ "$3" = "$P" ] || { echo "packed compress: give 'compress <which> $P' (shard count equal to P)"; exit 1; }
  packed_compress "$PWD" "$P" "$2" compress || exit 1
else
  echo "P > 1 is for render, compress or packcheck only"; exit 1
fi
rt=$(( $(date +%s) - start )); m=$(( (rt * 3 + 1) / 2 ))
printf 'time limit now %s; runtime x 1.5 = %02d:%02d:%02d (to tighten the limit later; summary: ./run_main.sh longinput-runtimes)\n' "$LIMIT" $((m / 3600)) $((m % 3600 / 60)) $((m % 60))
echo "runtime_seconds=$rt"
