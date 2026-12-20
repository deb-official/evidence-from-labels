#!/bin/bash
#SBATCH -N 1 -n 1 -c 8 --mem=64G -o logs/%x-%j.out
#SBATCH --gres=gpu:a100:1
# Protocol v4 draft 11, held-out job: the reference shift (section 3, rival 7), seeds 21-23: refshift_v4.py on the
# look run of the same seed (measure_<seed>, which must be done), marks 0, 2, 4, 8 and 16, like 5e-5, with the
# lcd_ref.json fixed at the lock (its SHA-256 begins with REF_PREFIX). From reh_scripts/reh_looks.sbatch (the
# rehearsal's, on measuring run 921) with section 3's held-out settings: the kept split of the 779 held-out probes.
# refshift_v4.py and lcd_ref.json are the locked copies placed in the held-out folder before the first submission;
# refshift_v4.py's SHA-256 is checked here (REFSHIFT_SHA, filled at the lock; round 6 C's S5). It runs with -P, so the
# held-out folder that holds it is not put on the import path and nothing there can stand in for a module (draft 10).
# Submit it only through lcd_submit.py (PROTOCOL.md section 7.4), from the locked code folder, as
#   python lcd_submit.py submissions.jsonl refshift SEED step /scratch/$USER/evid/held/refshift_SEED.json -- -p gpu
#   --time=01:00:00 --constraint=a100@80g jobs/refshift_step.sbatch
# lcd_submit.py names the job evidence-lcd-held, adds --no-requeue, exports LCD_SEED and LCD_OUT, and records this
# file's SHA-256, which lcd_read.py compares with SCRIPTS. It takes exactly these SBATCH_ARGS, --time being this
# part's limit (lcd_read.LIMITS: 1 hour; draft 10), and refuses while a recorded job of this part is still queued. A
# job cut off at the limit is submitted again the same way, once it has left the queue, and starts the part again.
# Before the run (section 7.4; draft 10): the interpreter's SHA-256 and its environment's list of distributions
# (FACTS9.md section 2); the SHA-256 of the code folder's Python files (CODE_SHA; FACTS10.md section 3), which every
# job of the part checks, continuations included; the quick listing of the model folder it loads (QWEN_LIST: each
# file's path, size and time); and the SHA-256 of the kept split and of refshift_v4.py (KEPT_SHA and REFSHIFT_SHA).
# Each is filled at the lock; while one reads PENDING the job stops there. The caches go under
# /scratch/$USER/evid/cache (FACTS10.md section 3).
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"
echo "bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94  $(readlink -f "$PYTHON")" | sha256sum -c --quiet - || { echo "PYTHON does not resolve to the locked interpreter (section 7.4)" >&2; exit 2; }
test "$("$PYTHON" -I -c "import importlib.metadata as m; print(''.join(x+'\n' for x in sorted(f'{d.metadata[\"Name\"].lower()}=={d.version}' for d in m.distributions())), end='')" | sha256sum | cut -d' ' -f1)" = 6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99 || { echo "the environment's distributions are not the locked ones (section 7.4)" >&2; exit 2; }
export PYTHONPATH="$PWD/src"; test -f "$PYTHONPATH/evidence/numeric.py" || { echo "no src/evidence/numeric.py in $PWD: submit from the locked code folder" >&2; exit 2; }
CODE_SHA=bee502ff8c1b5b7d3b404a22a515b87649ee4ac5c3ad9e9d74e62963af6b5fd9
test "$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)" = "$CODE_SHA" || { echo "the code folder's Python files are not the locked code (CODE_SHA; section 7.4)" >&2; exit 2; }
D=/scratch/$USER/evid; H=$D/held
QWEN_LIST=c1a7892ca9ca1c9fc38378f8551370736a26ae9a9309c1dd619b75838ddf3609
test "$(find -L /scratch/$USER/empty-trap-models/Qwen3-4B -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)" = "$QWEN_LIST" || { echo "the Qwen3-4B folder's listing is not the locked one (QWEN_LIST; section 7.4)" >&2; exit 2; }
export HF_HOME=$D/cache/hf XDG_CACHE_HOME=$D/cache/xdg TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
SPLIT=$H/split_lcd_held_kept.json; KEPT_SHA=cc8233d3658f6cfaab81dadd5294673dc467ff216bfb95692d9ceb9519613fd7
echo "$KEPT_SHA  $SPLIT" | sha256sum -c --quiet - || { echo "the kept split is not the locked one (KEPT_SHA; section 7.4)" >&2; exit 2; }
"$PYTHON" -I -c 'import json, sys; n = len(json.load(open(sys.argv[1]))["probe"]); sys.exit(0 if n == 779 else "kept split: %d probes, not 779" % n)' "$SPLIT"
REFSHIFT_SHA=6c064a33da0d0e6b937bf4c3f060367cd7a9328c716ee8970aaf8fd693fab50c
echo "$REFSHIFT_SHA  $H/refshift_v4.py" | sha256sum -c --quiet - || { echo "refshift_v4.py is not the locked one (REFSHIFT_SHA; section 7.4)" >&2; exit 2; }
case "$LCD_SEED" in 21|22|23) ;; *) echo "seed $LCD_SEED is not a reference-shift seed (21-23)" >&2; exit 2;; esac
test "$LCD_OUT" = "$H/refshift_$LCD_SEED.json" || { echo "LCD_OUT must be $H/refshift_$LCD_SEED.json" >&2; exit 2; }
sha256sum "$H/lcd_ref.json" | grep -q '^6eb9ed3a21ff0aef'
M=$H/measure_$LCD_SEED
test -e $M/done
export LIKE=5e-5
"$PYTHON" -s -P -W ignore $H/refshift_v4.py $D/nat/lcd.jsonl $SPLIT $H/lcd_ref.json $M $LCD_OUT
cd "$(dirname "$LCD_OUT")" && sha256sum "$(basename "$LCD_OUT")" > "$(basename "$LCD_OUT").written_by_${SLURM_JOB_ID}.sha256"
