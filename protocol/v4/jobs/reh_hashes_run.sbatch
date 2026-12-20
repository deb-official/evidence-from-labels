#!/bin/bash
#SBATCH -N 1 -n 1 -c 4 --mem=8G -o logs/%x-%j.out
# Protocol v4 draft 11: the full content hashes rehearsed (section 7.1; FACTS10.md sections 3 and 5). jobs/hashes_run.sbatch
# with the rehearsal's output folder; every hashing line is the held-out script's. It reads no probe. lcd_read.py
# --rehearse requires the environment's and both model folders' hashes to be the measured ones (lcd_read.HASHES) and
# reports the code's and the two listings' (the rehearsal's code folder is not the locked one).
# Submit it from the rehearsal's code folder (lcd_read.REH_CODE_DIR), with draft 10's lcd_submit.py, after the
# rescoring rehearsal:
#   python lcd_submit.py --rehearse /scratch/$USER/evid/reh/sub/submissions_reh11.jsonl hashes - run
#   /scratch/$USER/evid/reh/sub/hashes_after -- -p short --time=1-00:00:00 jobs/reh_hashes_run.sbatch
# Its SHA-256 is put in lcd_read.REH_SCRIPTS["hashes_run"] before the rehearsal's first submission (section 7.1,
# rehearsal step 3). The sort order of find's output is the C locale's, as in the held-out script.
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C
: "${LCD_SEED:?}" "${LCD_OUT:?}"
test -d src || { echo "no src in $PWD: submit from the rehearsal's code folder" >&2; exit 2; }
D=/scratch/$USER/evid; R=$D/reh
test "$LCD_SEED" = "-" || { echo "the full content hashes take LCD_SEED -" >&2; exit 2; }
test "$LCD_OUT" = "$R/sub/hashes_after" || { echo "LCD_OUT must be $R/sub/hashes_after" >&2; exit 2; }
mkdir -p "$LCD_OUT"
E=$(cd -P /projects/MLIRLab/mistill/envs/mistill && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
Q=$(cd -P /scratch/$USER/empty-trap-models/Qwen3-4B && find -L . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
L=$(cd -P /scratch/$USER/empty-trap-models/Llama-3.1-8B-Instruct && find -L . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
C=$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
QL=$(find -L /scratch/$USER/empty-trap-models/Qwen3-4B -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)
LL=$(find -L /scratch/$USER/empty-trap-models/Llama-3.1-8B-Instruct -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)
printf 'environment %s\nqwen %s\nllama %s\ncode %s\nqwen_listing %s\nllama_listing %s\n' "$E" "$Q" "$L" "$C" "$QL" "$LL" > "$LCD_OUT/hashes.txt"
cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"
