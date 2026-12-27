#!/bin/bash
#SBATCH -N 1 -n 1 -c 8 --mem=64G -o logs/%x-%j.out
#SBATCH --gres=gpu:h100:1
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"
echo "e3cb8a51823871aa727c536610be96cd7351378dd3344c5cb6c84eacd959f12b  $(readlink -f "$PYTHON")" | sha256sum -c --quiet -
test "$("$PYTHON" -I -c "import importlib.metadata as m; print(''.join(x+'\n' for x in sorted(f'{d.metadata[\"Name\"].lower()}=={d.version}' for d in m.distributions())), end='')" | sha256sum | cut -d' ' -f1)" = "6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99"
export PYTHONPATH="$PWD/src"
CODE_SHA=1341816b6eb66f1e6ebb833f01650f679ffbae9845171f5095db2e164aad362b
test "$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)" = "$CODE_SHA"
D=/scratch/$USER/evid; H=$D/llama7; P="$PYTHON -s -W ignore -m evidence.numeric"
LLAMA_LIST=d9c4ef4864247fa3b2d1facfa12e04ae99be21b2d78cf24b01c9cc26edb5ded3
test "$(find -L /scratch/$USER/empty-trap-models/Llama-3.1-8B-Instruct -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)" = "$LLAMA_LIST"
export EVIDENCE_MODELS=/scratch/$USER/empty-trap-models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$D/cache/hf XDG_CACHE_HOME=$D/cache/xdg TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
SPLIT=$H/split_lcd_llama300.json
echo "59a0955332c273523217bb2760a6efa3c58d67de58656134859b2d772e542067  $SPLIT" | sha256sum -c --quiet -
echo "4bba94887de72badf2af2259aa3dec850371cdb780695531933952e8954eb0c9  $D/nat/lcd.jsonl" | sha256sum -c --quiet -
case "$LCD_SEED" in 47|48|49) ;; *) echo "seed $LCD_SEED is not a fresh outcome seed (47-49)" >&2; exit 2;; esac
test "$LCD_OUT" = "$H/outcome_$LCD_SEED"
$P train --problems $D/nat/lcd.jsonl --split $SPLIT --model Llama-3.1-8B-Instruct --max-new 1024 --k 8 --prompts 16 --eval-batch 32 --sample-rows 64 --budget 16000 --lr 5e-5 --steps 100 --eval-at 0,100 --end-sample 64 --end-max-new 2048 --save-final --snapshot-every 10 --seed $LCD_SEED --out $LCD_OUT
cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"
