#!/bin/bash
# Protocol v2's addenda for one setting (protocol/v2/PROTOCOL.md, section 9, block 2), once its passes in
# protocol/v2/addendum.tsv have finished: its addenda file, begun as a copy of its locked predictions; the pass bar,
# from its start run; the frozen copy's summary, from its frozen pass; and the starting model's methods for its
# slate, from its 16-sample passes (on a GPU).
#
#   S=toxicspans-Qwen3-4B OUT=<the passes' folder> sbatch slurm/addenda.sbatch
#
# S is one of the four settings of addendum.tsv. From the environment besides: OUT (default runs/), PYTHON,
# EVIDENCE_MODELS and EVIDENCE_DATA. The slate is the setting's locked one (protocol/v2/selection), hotel's the
# protocol's. The addenda file must not exist yet: to begin again, remove it. Put partition, account and GPU type on
# the sbatch line.
#SBATCH --job-name=evidence-addenda
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=96G --gres=gpu:1
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out="${OUT:-runs}" python="${PYTHON:-python}" more=()
case "${S:-}" in
  toxicspans-Qwen3-4B) passes=toxicspans_qwen L=24 ;;
  hatexplain-Qwen3-4B) passes=hatexplain_qwen L=32 ;;
  toxicspans-Llama-3.1-8B-Instruct) passes=toxicspans_llama L=24 ;;
  hotel-Qwen3-4B) passes=hotel_qwen L=40 slate=codes,plant,sentence,recall,brevity,frozen more=(--extra-items 50) ;;
  *) echo "S: not one of the four settings of protocol/v2/addendum.tsv: ${S:-unset}"; exit 1 ;;
esac
model="${S#*-}"
if [[ -z "${slate:-}" ]]; then
  slate=$("$python" -c 'import json, sys; print(",".join(json.load(open(sys.argv[1]))["slate"]))' \
    "protocol/v2/selection/$S.json")
fi
file="protocol/v2/addenda/$S.json"
if [[ -e "$file" ]]; then echo "$file: already begun (to begin again, remove it)"; exit 1; fi
mkdir -p protocol/v2/addenda
cp "protocol/v2/predictions/$S.json" "$file"
echo "[$(date +%T)] $S: bar"
"$python" -W ignore -m evidence.predict bar --predictions "$file" --run "$out/${passes}_start" \
  --planned protocol/v2/addendum.tsv --lock protocol/v2/lock.json --codes protocol/v2/codes.tsv
echo "[$(date +%T)] $S: the frozen copy's summary"
"$python" -W ignore -m evidence.predict add-reward --predictions "$file" \
  --summary "$out/${passes}_frozen/frozen_L$L.json"
echo "[$(date +%T)] $S: the starting model's methods for $slate"
"$python" -W ignore -m evidence.predict model --predictions "$file" \
  --files "$out/${passes}_samples_*/candidates_*.jsonl.gz" --rewards "$slate" \
  --extra "frozen=evidence.predict:frozen_copy:$model" ${more[@]+"${more[@]}"}
echo "[$(date +%T)] finished: $file"
