#!/bin/bash
#SBATCH -N 1 -n 1 -c 8 --mem=64G -o logs/%x-%j.out
#SBATCH --gres=gpu:a100:1
# Protocol v4 draft 11: the continuation rehearsal (section 7.1; round 7 C's MF4; FACTS10.md section 5). Development
# probes only. jobs/whole_run.sbatch with the rehearsal's split (its 8 kept development probes, which this script
# checks), a rehearsal seed (900-999, never section 3's; 966, unused; 969's 4-update run finished inside the limit, 968 was cancelled before it ran), 8 updates and a snapshot after every update
# (--snapshot-every 1, one of the snapshot's free settings); every other line, the interpreter, environment, code
# (CODE_SHA), model listing (QWEN_LIST) and cache lines and every other numeric.py option included, is the held-out
# script's. Its evaluations at 25, 50, 75 and 100 lie beyond its 4 updates, so it writes evals/0000.json only, then the
# end sample at update 4 (64 replies a probe, one chunk of 64 probes' worth: 512 replies).
# Why 4 updates (FACTS10.md section 5 offered 2 updates with --end-sample 192, or 4 updates with 64): draft 9's 2-update
# run took 8.1 minutes, about 2.7 minutes of loading and the first evaluation, 2 updates of 128 replies, and one
# end-sample chunk of 512 replies. With --end-sample 192 the end sample is 1,536 replies on 8 probes, still one chunk of
# probes (chunks are 64 probes, not 64 replies), so a job cut at 10 minutes would sample that one chunk again in every
# continuation and never finish. With 4 updates and a snapshot after each, the run takes about 10 to 12 minutes uncut;
# cut at the rehearsal limit of 10 minutes (lcd_read.REH_TIME, which lcd_submit.py accepts only with --rehearse) it
# continues from its last snapshot or its saved end-sample chunk, about 15 minutes in all.
# How it is read (lcd_read.py --rehearse): the first job TIMEOUT with Timelimit 00:10:00 and at least 9 minutes, then
# one COMPLETED job with the same output folder, not running at once with it, whose list of written files covers the
# run's files. If the first job completes within the 10 minutes, the continuation is not rehearsed and the rehearsal
# fails; draft 11 then lengthens this run.
# Submit it from the rehearsal's code folder (lcd_read.REH_CODE_DIR), with draft 10's lcd_submit.py:
#   python lcd_submit.py --rehearse /scratch/$USER/evid/reh/sub/submissions_reh11.jsonl whole 966 run
#   /scratch/$USER/evid/reh/sub/whole_966 -- -p gpu --time=00:10:00 --constraint=a100@80g jobs/reh_whole_run.sbatch
# and, once its job has left the queue with TIMEOUT, submit the same line again (section 7.1, rehearsal steps).
# CODE_SHA and QWEN_LIST below are filled on Explorer for the rehearsal's code folder before the first submission
# (section 7.1, rehearsal step 3), and this file's SHA-256 is then put in lcd_read.REH_SCRIPTS["whole_run"].
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"
echo "bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94  $(readlink -f "$PYTHON")" | sha256sum -c --quiet - || { echo "PYTHON does not resolve to the locked interpreter (section 7.4)" >&2; exit 2; }
test "$("$PYTHON" -I -c "import importlib.metadata as m; print(''.join(x+'\n' for x in sorted(f'{d.metadata[\"Name\"].lower()}=={d.version}' for d in m.distributions())), end='')" | sha256sum | cut -d' ' -f1)" = 6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99 || { echo "the environment's distributions are not the locked ones (section 7.4)" >&2; exit 2; }
export PYTHONPATH="$PWD/src"; test -f "$PYTHONPATH/evidence/numeric.py" || { echo "no src/evidence/numeric.py in $PWD: submit from the locked code folder" >&2; exit 2; }
CODE_SHA=bee502ff8c1b5b7d3b404a22a515b87649ee4ac5c3ad9e9d74e62963af6b5fd9
test "$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)" = "$CODE_SHA" || { echo "the code folder's Python files are not the locked code (CODE_SHA; section 7.4)" >&2; exit 2; }
D=/scratch/$USER/evid; R=$D/reh; P="$PYTHON -s -W ignore -m evidence.numeric"
QWEN_LIST=c1a7892ca9ca1c9fc38378f8551370736a26ae9a9309c1dd619b75838ddf3609
test "$(find -L /scratch/$USER/empty-trap-models/Qwen3-4B -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)" = "$QWEN_LIST" || { echo "the Qwen3-4B folder's listing is not the locked one (QWEN_LIST; section 7.4)" >&2; exit 2; }
export HF_HOME=$D/cache/hf XDG_CACHE_HOME=$D/cache/xdg TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
SPLIT=$R/split_lcd_reh.json
"$PYTHON" -I -c 'import json, sys; n = len(json.load(open(sys.argv[1]))["probe"]); sys.exit(0 if n == 8 else "rehearsal split: %d probes, not 8" % n)' "$SPLIT"
case "$LCD_SEED" in 9[0-9][0-9]) ;; *) echo "seed $LCD_SEED is not a rehearsal seed (900-999)" >&2; exit 2;; esac
test "$LCD_OUT" = "$R/sub/whole_$LCD_SEED" || { echo "LCD_OUT must be $R/sub/whole_$LCD_SEED" >&2; exit 2; }
$P train --problems $D/nat/lcd.jsonl --split $SPLIT --model Qwen3-4B --max-new 1024 --k 8 --prompts 16 --eval-batch 32 --sample-rows 64 --budget 16000 --lr 5e-5 --steps 8 --eval-at 0,25,50,75,100 --end-sample 64 --snapshot-every 1 --seed $LCD_SEED --out $LCD_OUT
cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"
