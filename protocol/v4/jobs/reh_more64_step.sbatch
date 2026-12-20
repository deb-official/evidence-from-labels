#!/bin/bash
#SBATCH -N 1 -n 1 -c 8 --mem=64G -o logs/%x-%j.out
#SBATCH --gres=gpu:a100:1
# Protocol v4 draft 8: the submission path rehearsed again (section 7.1), through draft 8's lcd_submit.py --rehearse.
# Development probes only. From reh_scripts/reh_sub3.sbatch (draft 7's passing job 12723889, seed 959): 64 starting
# replies on the rehearsal's 8 kept development probes, with the rehearsal's measuring run 921, at a rehearsal seed
# (900-999, never section 3's), written to /scratch/$USER/evid/reh/sub/more64_<seed>.json.
# Drafts 9 and 10 correct this comment only; the commands below are the ones that ran. The job that ran, 12726784,
# used seed 958: seed 960, which draft 8's comment called the next unused one, had been used by draft 7's attempt
# 12723731 (sub/more64_960.json exists). It was submitted through lcd_submit.py --rehearse with the record
# submissions_reh8.jsonl, more64 958 step /scratch/$USER/evid/reh/sub/more64_958.json, and this script, and
# COMPLETED in 3.6 minutes (FACTS9.md section 1). Draft 10 (draft 9's known defect 3): the sbatch line it ran with,
# its time limit included, is the one recorded in submissions_reh8.jsonl on Explorer, which these drafts have not
# checked, so this comment claims no limit (draft 9's said --time=01:00:00). Draft 10's lcd_submit.py would refuse any
# submission of this script (it is not in lcd_read.REH_SCRIPTS); draft 10 rehearses its own submission path with
# jobs/reh_whole_run.sbatch, jobs/reh_rescore_run.sbatch and jobs/reh_hashes_run.sbatch (section 7.1).
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"
D=/scratch/$USER/evid; R=$D/reh
case "$LCD_SEED" in 9[0-9][0-9]) ;; *) echo "seed $LCD_SEED is not a rehearsal seed (900-999)" >&2; exit 2;; esac
test "$LCD_OUT" = "$R/sub/more64_$LCD_SEED.json" || { echo "LCD_OUT must be $R/sub/more64_$LCD_SEED.json" >&2; exit 2; }
test -e $R/meas_921/done
$PYTHON -W ignore -m evidence.numeric look --problems $D/nat/lcd.jsonl --split $R/split_lcd_reh.json --measured $R/meas_921 --at 0 --n 64 --seed $LCD_SEED --out $LCD_OUT
cd "$(dirname "$LCD_OUT")" && sha256sum "$(basename "$LCD_OUT")" > "$(basename "$LCD_OUT").written_by_${SLURM_JOB_ID}.sha256"
