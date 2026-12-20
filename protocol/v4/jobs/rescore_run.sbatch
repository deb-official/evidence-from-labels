#!/bin/bash
#SBATCH -N 1 -n 1 -c 16 --mem=32G -o logs/%x-%j.out
# Protocol v4 draft 11, held-out job: rescoring (section 7.5; FACTS9.md section 4), a report only. lcd_rescore.py scores
# every kept reply text of the held-out runs again with numeric.py's own paid() and writes the rescored copies and
# rescore_agreement.json to $H/rescored, apart from the runs. The runs named: every held-out folder output with reply
# texts (the outcome runs 41-43, the measuring runs of the look and the shuffled look 21-23, the short runs 51-53, the
# Llama runs 44-46 and the whole runs 71-73: 18 runs). With --done-only (draft 10; round 7 K's should-fix) a run
# without done is not read and is listed in the agreement file's not_done, so a run that failed for good does not
# block rescoring for the others; the job is submitted after every run's last job has ended, which lcd_read.py checks.
# A CPU job: no GPU, no constraint, no model.
# lcd_rescore.py is the locked copy placed in the held-out folder before the first submission; its SHA-256 is checked
# here (RESCORE_SHA, filled at the lock; lcd_read.RESCORE_SHA holds the same value and the reader compares it with
# the agreement file's made_with). It runs with -P, so the held-out folder that holds it is not put on the import path
# and nothing there can stand in for evidence.numeric (draft 10; round 7 C's S3).
# Submit it only through lcd_submit.py (PROTOCOL.md section 7.4), from the locked code folder, after every run, as
#   python lcd_submit.py submissions.jsonl rescore - run /scratch/$USER/evid/held/rescored -- -p short
#   --time=1-00:00:00 jobs/rescore_run.sbatch
# lcd_submit.py names the job evidence-lcd-held, adds --no-requeue, exports LCD_SEED (-) and LCD_OUT, and records this
# file's SHA-256, which lcd_read.py compares with SCRIPTS. It takes exactly these SBATCH_ARGS (lcd_read.LIMITS: 1 day
# on short; draft 10), and refuses while a recorded rescoring job is still queued. lcd_rescore.py keeps every output it
# has made with the same inputs and code, so a job cut off at its time limit is submitted again the same way and goes
# on.
# Before the run (section 7.4; draft 10): the interpreter's SHA-256 and its environment's list of distributions
# (FACTS9.md section 2); the SHA-256 of the code folder's Python files (CODE_SHA; FACTS10.md section 3; lcd_rescore.py
# imports evidence.numeric for paid()); and lcd_rescore.py's SHA-256 (RESCORE_SHA). Each is filled at the lock; while
# one reads PENDING the job stops there. The caches go under /scratch/$USER/evid/cache (FACTS10.md section 3).
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C
: "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"
echo "bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94  $(readlink -f "$PYTHON")" | sha256sum -c --quiet - || { echo "PYTHON does not resolve to the locked interpreter (section 7.4)" >&2; exit 2; }
test "$("$PYTHON" -I -c "import importlib.metadata as m; print(''.join(x+'\n' for x in sorted(f'{d.metadata[\"Name\"].lower()}=={d.version}' for d in m.distributions())), end='')" | sha256sum | cut -d' ' -f1)" = 6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99 || { echo "the environment's distributions are not the locked ones (section 7.4)" >&2; exit 2; }
export PYTHONPATH="$PWD/src"; test -f "$PYTHONPATH/evidence/numeric.py" || { echo "no src/evidence/numeric.py in $PWD: submit from the locked code folder" >&2; exit 2; }
CODE_SHA=bee502ff8c1b5b7d3b404a22a515b87649ee4ac5c3ad9e9d74e62963af6b5fd9
test "$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)" = "$CODE_SHA" || { echo "the code folder's Python files are not the locked code (CODE_SHA; section 7.4)" >&2; exit 2; }
D=/scratch/$USER/evid; H=$D/held
export HF_HOME=$D/cache/hf XDG_CACHE_HOME=$D/cache/xdg TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
RESCORE_SHA=6ffbcdd406185dc437cdc736c6a9e4cdd5298c120780596162e7e7bf62d48e98
echo "$RESCORE_SHA  $H/lcd_rescore.py" | sha256sum -c --quiet - || { echo "lcd_rescore.py is not the locked one (RESCORE_SHA; section 7.4)" >&2; exit 2; }
test "$LCD_SEED" = "-" || { echo "rescoring takes LCD_SEED -" >&2; exit 2; }
test "$LCD_OUT" = "$H/rescored" || { echo "LCD_OUT must be $H/rescored" >&2; exit 2; }
RUNS=""
for S in 41 42 43; do RUNS="$RUNS $H/outcome_$S"; done
for S in 21 22 23; do RUNS="$RUNS $H/measure_$S $H/measure_shuf_$S"; done
for S in 51 52 53; do RUNS="$RUNS $H/short_$S"; done
for S in 44 45 46; do RUNS="$RUNS $H/llama_$S"; done
for S in 71 72 73; do RUNS="$RUNS $H/whole_$S"; done
"$PYTHON" -s -P -W ignore $H/lcd_rescore.py --done-only $D/nat/lcd.jsonl "$LCD_OUT" $RUNS
cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"
