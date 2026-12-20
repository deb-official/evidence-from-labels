#!/bin/bash
#SBATCH -N 1 -n 1 -c 16 --mem=32G -o logs/%x-%j.out
# Protocol v4 draft 11: rescoring rehearsed again (section 7.1; FACTS10.md section 5). Development probes only.
# jobs/rescore_run.sbatch, with --done-only and python -P as there, on the rehearsal's folder outputs: the measuring
# runs 921 (look and shuffled), the short run 951, the 2-update whole and Llama runs 971 and 944 of the format
# rehearsal, draft 9's folder rehearsal's whole run 970 and the continuation rehearsal's whole run 969
# (jobs/reh_whole_run.sbatch). lcd_rescore.py is draft 10's copy placed in the rehearsal's folder; its SHA-256 is
# printed to the log, and lcd_read.py --rehearse prints the agreement file's made_with beside it. The rescored copies
# and rescore_agreement.json go to /scratch/$USER/evid/reh/sub/rescored10, apart from every rehearsed run and from
# draft 9's rescored folder. A CPU job: no GPU, no constraint, no model.
# Submit it from the rehearsal's code folder (lcd_read.REH_CODE_DIR), with draft 11's lcd_submit.py, once the whole
# run 966 has a COMPLETED job:
#   python lcd_submit.py --rehearse /scratch/$USER/evid/reh/sub/submissions_reh11.jsonl rescore - run
#   /scratch/$USER/evid/reh/sub/rescored10 -- -p short --time=1-00:00:00 jobs/reh_rescore_run.sbatch
# CODE_SHA below is filled on Explorer for the rehearsal's code folder before the first submission (section 7.1,
# rehearsal step 3), and this file's SHA-256 is then put in lcd_read.REH_SCRIPTS["rescore_run"].
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C
: "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"
echo "bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94  $(readlink -f "$PYTHON")" | sha256sum -c --quiet - || { echo "PYTHON does not resolve to the locked interpreter (section 7.4)" >&2; exit 2; }
test "$("$PYTHON" -I -c "import importlib.metadata as m; print(''.join(x+'\n' for x in sorted(f'{d.metadata[\"Name\"].lower()}=={d.version}' for d in m.distributions())), end='')" | sha256sum | cut -d' ' -f1)" = 6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99 || { echo "the environment's distributions are not the locked ones (section 7.4)" >&2; exit 2; }
export PYTHONPATH="$PWD/src"; test -f "$PYTHONPATH/evidence/numeric.py" || { echo "no src/evidence/numeric.py in $PWD: submit from the locked code folder" >&2; exit 2; }
CODE_SHA=bee502ff8c1b5b7d3b404a22a515b87649ee4ac5c3ad9e9d74e62963af6b5fd9
test "$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)" = "$CODE_SHA" || { echo "the code folder's Python files are not the locked code (CODE_SHA; section 7.4)" >&2; exit 2; }
D=/scratch/$USER/evid; R=$D/reh
export HF_HOME=$D/cache/hf XDG_CACHE_HOME=$D/cache/xdg TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
sha256sum "$R/lcd_rescore.py"
test "$LCD_SEED" = "-" || { echo "rescoring takes LCD_SEED -" >&2; exit 2; }
test "$LCD_OUT" = "$R/sub/rescored10" || { echo "LCD_OUT must be $R/sub/rescored10" >&2; exit 2; }
RUNS="$R/meas_921 $R/meas_921_shuf $R/short_951 $R/whole_971_2updates $R/llama_944_2updates $R/sub/whole_970 $R/sub/whole_969 $R/sub/whole_966"
"$PYTHON" -s -P -W ignore $R/lcd_rescore.py --done-only $D/nat/lcd.jsonl "$LCD_OUT" $RUNS
cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"
