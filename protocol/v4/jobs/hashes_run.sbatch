#!/bin/bash
#SBATCH -N 1 -n 1 -c 4 --mem=8G -o logs/%x-%j.out
# Protocol v4 draft 11, held-out job: the full content hashes (section 7.4; FACTS10.md section 3; round 7 C's MF1 and
# S5, K's must-fix). It hashes the content of every file of the environment, of both model folders and of the code
# folder's Python files, and the quick listings of both model folders that every GPU job checks, and writes them to
# $LCD_OUT/hashes.txt, one line "<name> <SHA-256>" each, in lcd_read.HASHES' order: environment, qwen, llama, code,
# qwen_listing, llama_listing. lcd_read.py requires both jobs' files to equal HASHES, or the test is void. It records
# and does not refuse, so a difference is kept as evidence. A CPU job: no GPU, no constraint, no Python.
# The environment is hashed as it was measured (FACTS10.md section 3): `cd -P DIR && find . -type f`, links not
# followed (a link inside it is not hashed: section 6's residual trust); each model folder with `cd -P DIR && find -L .`,
# links followed.
# Two jobs, each submitted only through lcd_submit.py (PROTOCOL.md section 7.4), from the locked code folder, as
#   python lcd_submit.py submissions.jsonl hashes - run /scratch/$USER/evid/held/hashes_before -- -p short
#   --time=1-00:00:00 jobs/hashes_run.sbatch
# once, ended before the first held-out submission, and again with hashes_after in place of hashes_before once every
# other held-out job has ended, before the manifest commit (section 7.6). lcd_submit.py names the job
# evidence-lcd-held, adds --no-requeue, exports LCD_SEED (-) and LCD_OUT, and records this file's SHA-256, which
# lcd_read.py compares with SCRIPTS. It takes exactly these SBATCH_ARGS (lcd_read.LIMITS: 1 day on short) and refuses
# while any recorded hashes job is still queued. FACTS10.md section 3 measured the three trees in 354 seconds on 4
# cores, so one job takes about 6 minutes; a job that fails is submitted again the same way and starts again.
# The sort order of find's output is the C locale's: the script sets LC_ALL=C (draft 11); the locked values were
# measured in Explorer's login shell, whose C.UTF-8 sorts the same (section 7.4).
# The last line writes section 6's list of written files.
set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C
: "${LCD_SEED:?}" "${LCD_OUT:?}"
test -d src || { echo "no src in $PWD: submit from the locked code folder" >&2; exit 2; }
D=/scratch/$USER/evid; H=$D/held
test "$LCD_SEED" = "-" || { echo "the full content hashes take LCD_SEED -" >&2; exit 2; }
case "$LCD_OUT" in "$H/hashes_before"|"$H/hashes_after") ;; *) echo "LCD_OUT must be $H/hashes_before or $H/hashes_after" >&2; exit 2;; esac
mkdir -p "$LCD_OUT"
E=$(cd -P /projects/MLIRLab/mistill/envs/mistill && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
Q=$(cd -P /scratch/$USER/empty-trap-models/Qwen3-4B && find -L . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
L=$(cd -P /scratch/$USER/empty-trap-models/Llama-3.1-8B-Instruct && find -L . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
C=$(find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
QL=$(find -L /scratch/$USER/empty-trap-models/Qwen3-4B -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)
LL=$(find -L /scratch/$USER/empty-trap-models/Llama-3.1-8B-Instruct -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1)
printf 'environment %s\nqwen %s\nllama %s\ncode %s\nqwen_listing %s\nllama_listing %s\n' "$E" "$Q" "$L" "$C" "$QL" "$LL" > "$LCD_OUT/hashes.txt"
cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"
