#!/bin/bash
#SBATCH -N 1 -n 1 -c 8 --mem=64G -o logs/%x-%j.out
#SBATCH --gres=gpu:a100:1
# Protocol v4 draft 11, held-out job: the whole Qwen run (section 3, rival 8), seeds 71-73: an outcome-style run to
# H = 100, greedy evaluations every 25 updates at 1,024 tokens, then 64 replies a kept probe at H. From reh_scripts/
# reh_runs.sbatch (its 2-update whole run) with section 3's held-out settings: the kept split of the 779 held-out
# probes, the seed from LCD_SEED, 100 updates. jobs/reh_whole_run.sbatch is this script at 4 updates on the
# rehearsal's split, for section 7.1's continuation rehearsal; nothing here can be overridden.
# Submit it only through lcd_submit.py (PROTOCOL.md section 7.4), from the locked code folder, as
#   python lcd_submit.py submissions.jsonl whole SEED run /scratch/$USER/evid/held/whole_SEED -- -p gpu
#   --time=08:00:00 --constraint=a100@80g jobs/whole_run.sbatch
# lcd_submit.py names the job evidence-lcd-held, adds --no-requeue, exports LCD_SEED and LCD_OUT, and records this
# file's SHA-256, which lcd_read.py compares with SCRIPTS. It takes exactly these SBATCH_ARGS, --time being this
# part's limit (lcd_read.LIMITS; draft 10), and refuses while a recorded job of this part is still queued. A job cut
# off at that limit (TIMEOUT) is submitted again the same way once it has left the queue: numeric.py goes on in the
# same folder from its snapshot (every 10 updates; the evaluations written after it are deleted and made again) and
# its saved end-sample chunks of 64 probes (section 6).
# Before the run (section 7.4; draft 10): the interpreter's SHA-256 and its environment's list of distributions
# (FACTS9.md section 2); the SHA-256 of the code folder's Python files (CODE_SHA; FACTS10.md section 3), which every
# job of the part checks, continuations included; the quick listing of the model folder it loads (QWEN_LIST: each
# file's path, size and time); and the kept split's SHA-256 (KEPT_SHA). Each is filled at the lock; while one reads
# PENDING the job stops there. The caches go under /scratch/$USER/evid/cache (FACTS10.md section 3).
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"
echo "bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94  $(readlink -f "$PYTHON")" | sha256sum -c --quiet - || { echo "PYTHON does not resolve to the locked interpreter (section 7.4)" >&2; exit 2; }
test "$("$PYTHON" -I -c "import importlib.metadata as m; print(''.join(x+'\n' for x in sorted(f'{d.metadata[\"Name\"].lower()}=={d.version}' for d in m.distributions())), end='')" | sha256sum | cut -d' ' -f1)" = 6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99 || { echo "the environment's distributions are not the locked ones (section 7.4)" >&2; exit 2; }
export PYTHONPATH="$PWD/src"; test -f "$PYTHONPATH/evidence/numeric.py" || { echo "no src/evidence/numeric.py in $PWD: submit from the locked code folder" >&2; exit 2; }
CODE_SHA=bee502ff8c1b5b7d3b404a22a515b87649ee4ac5c3ad9e9d74e62963af6b5fd9
test "$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)" = "$CODE_SHA" || { echo "the code folder's Python files are not the locked code (CODE_SHA; section 7.4)" >&2; exit 2; }
D=/scratch/$USER/evid; H=$D/held; P="$PYTHON -s -W ignore -m evidence.numeric"
QWEN_LIST=c1a7892ca9ca1c9fc38378f8551370736a26ae9a9309c1dd619b75838ddf3609
test "$(find -L /scratch/$USER/empty-trap-models/Qwen3-4B -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)" = "$QWEN_LIST" || { echo "the Qwen3-4B folder's listing is not the locked one (QWEN_LIST; section 7.4)" >&2; exit 2; }
export HF_HOME=$D/cache/hf XDG_CACHE_HOME=$D/cache/xdg TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
SPLIT=$H/split_lcd_held_kept.json; KEPT_SHA=cc8233d3658f6cfaab81dadd5294673dc467ff216bfb95692d9ceb9519613fd7
echo "$KEPT_SHA  $SPLIT" | sha256sum -c --quiet - || { echo "the kept split is not the locked one (KEPT_SHA; section 7.4)" >&2; exit 2; }
"$PYTHON" -I -c 'import json, sys; n = len(json.load(open(sys.argv[1]))["probe"]); sys.exit(0 if n == 779 else "kept split: %d probes, not 779" % n)' "$SPLIT"
case "$LCD_SEED" in 71|72|73) ;; *) echo "seed $LCD_SEED is not a whole-run seed (71-73)" >&2; exit 2;; esac
test "$LCD_OUT" = "$H/whole_$LCD_SEED" || { echo "LCD_OUT must be $H/whole_$LCD_SEED" >&2; exit 2; }
$P train --problems $D/nat/lcd.jsonl --split $SPLIT --model Qwen3-4B --max-new 1024 --k 8 --prompts 16 --eval-batch 32 --sample-rows 64 --budget 16000 --lr 5e-5 --steps 100 --eval-at 0,25,50,75,100 --end-sample 64 --seed $LCD_SEED --out $LCD_OUT
cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"
