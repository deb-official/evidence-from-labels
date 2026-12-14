#!/bin/bash
# Runs the lines of a run list on one GPU per array task.
#
#   RUNS=protocol/runs.tsv sbatch --array=0-3 slurm/runs.sbatch
#
# A run list has one run per line: its name, a tab, and the module with its arguments (`train --model ...`). Array task i of N takes every
# N-th line and skips runs that are finished, so submitting the same command again resumes: a run that was stopped carries on from its last
# snapshot, and its log.txt goes on where it ended. {runs} in the arguments is the output folder. From
# the environment: OUT (default runs/), PYTHON, ONLY (a pattern that names must match), EVIDENCE_MODELS (local model folders, for nodes without
# a network) and EVIDENCE_DATA (the CodiEsp folder). Put partition, account and GPU type on the sbatch line: they differ between clusters.
#SBATCH --job-name=evidence
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=48G --gres=gpu:1
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out="${OUT:-runs}" python="${PYTHON:-python}" i=0 failed=0
grep -q '^[^#]' "$RUNS" || { echo "no runs in $RUNS"; exit 1; }
# A run list locked by a protocol (a lock.json beside it) runs only on the code that the lock names: a run started from
# other code would be rejected by the analysis only after its GPU hours were spent.
lock="$(dirname "$RUNS")/lock.json"
if [[ -e "$lock" ]]; then
  want="$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["code"])' "$lock")"
  have="$("$python" -c 'from evidence import code_id; print(code_id())')"
  [[ "$want" == "$have" ]] || { echo "the code id is $have; $lock names $want: check out the locked code"; exit 1; }
elif [[ -e "$(dirname "$RUNS")/PROTOCOL.md" ]]; then  # a protocol's runs come after its lock (v3 fills runs.tsv before it)
  echo "$RUNS: its protocol is not locked yet"; exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
while IFS=$'\t' read -r name args; do
  # ONLY is a pattern, so it is not quoted
  # shellcheck disable=SC2053
  [[ -z "$name" || "$name" == \#* || "$name" != ${ONLY:-*} ]] && continue
  if (((i++ % ${SLURM_ARRAY_TASK_COUNT:-1}) != ${SLURM_ARRAY_TASK_ID:-0})); then continue; fi
  if [[ -e "$out/$name/done" ]]; then continue; fi
  mkdir -p "$out/$name"
  echo "[$(date +%T)] $name"
  read -ra words <<< "${args//\{runs\}/$out}"
  "$python" -W ignore -m "evidence.${words[0]}" --out "$out/$name" "${words[@]:1}" >> "$out/$name/log.txt" 2>&1 </dev/null ||
    { failed=1; echo "failed: $(tail -1 "$out/$name/log.txt")"; }
done < "$RUNS"
echo "[$(date +%T)] finished"
exit "$failed"
