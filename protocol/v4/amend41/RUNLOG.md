# Amendment 4.1: run log (append only)

- 2026-12-21 00:31 EST: box launched (Lambda gpu_8x_a100_80gb_sxm4, us-east-1, $25.52/hr; 8x NVIDIA A100-SXM4-80GB,
  240 CPUs). Host name lam1, time zone America/New_York, NTP on. User saharoy.d; Explorer's paths.
- 2026-12-21 00:33 EST: Slurm 21.08.5 (Ubuntu package), single node lam1 (Gres gpu:a100:8, Feature a100@80g),
  partitions gpu (8 h) and short (1 day), slurmdbd accounting, cluster "lambda".
  Two departures from section 7.8's setup text, neither touching a decision rule:
  1. FirstJobId is 60000000, not 90000000: this Slurm build caps job ids at 67,043,328 (MAX_JOB_ID). The reader
     checks for ids in both records directly; Explorer's ids are near 12.7 million, so they cannot meet.
  2. No cgroup plugins (proctrack/linuxproc, task/affinity, jobacct_gather/linux): the box runs cgroup v2 and this
     Slurm's cgroup plugin needs the v1 freezer. Each job still sees only its GPU through gres (CUDA_VISIBLE_DEVICES).
- 2026-12-21 00:35 EST: Qwen3-4B weights fetched from Hugging Face at revision 1cfa9a7208912126459214e8b04321603b3df60c (the
  revision Explorer's copy records; its three safetensors' SHA-256 equal Explorer's); every other file of the folder
  and every file time copied from Explorer. Environment, measuring runs 21-23 and the code folder (without Explorer's
  record and logs) copied from Explorer, to be checked against SHA-256 lists made on Explorer (job lam-stage).
- 2026-12-21 01:06 EST: copies checked. Environment (28,484 files), measuring runs 21-23 (66 files), the Qwen folder
  (42 files; its listing hash equals the locked qwen_listing) and the code folder all match the SHA-256 lists made on
  Explorer. Copy method: Explorer to the box directly over ssh, with a temporary key authorized on the box for
  Explorer's two login addresses only and removed after each copy (nothing passed through a third machine).
  The environment's interpreter links to uv's CPython 3.11.16 under ~/.local/share/uv/python; that installation
  (4,223 files) was copied the same way and checked against a SHA-256 list made on Explorer; the interpreter's
  SHA-256 is the same on both machines.
- 2026-12-21 01:06 EST: job 60000000 (hashes, before the box's runs) COMPLETED in 1:01. Environment, qwen, code and
  qwen_listing equal the locked values; the Llama lines differ, as expected, since no Llama part runs on the box.
- 2026-12-21 01:07-01:08 EST: jobs 60000001-60000012 submitted through lcd_submit.py into submissions_lambda.jsonl
  (short 51-53 run; more64 61-63, heat05 64-66 and heat07 67-69 steps), 8 running and 4 waiting for a GPU.
  These parts' earlier Explorer attempts were cancelled while queued and count as attempts (section 6).
- 2026-12-21 ~11:35 EST: the author's go for amendment 4.2: llama 44-46 and whole 71-73 move to the box, and the box
  runs until they finish. At 11:40 EST their Explorer jobs 12761999-12762001 and 12762569-12762571, queued since
  00:08 and 01:10, were cancelled while still queued (scancel --state=PENDING; no start, 0 minutes; one attempt each,
  section 6).
- 2026-12-21 11:40-11:49 EST: the Llama folder copied Explorer to the box directly (temporary key, removed after the
  copy). On Explorer /scratch/saharoy.d/empty-trap-models/Llama-3.1-8B-Instruct holds 2 files and 12 links into
  /projects/MLIRLab/mistill/models/Llama-3.1-8B-Instruct; the box got the same links and, at the same path, the 12
  files they point to, with their times (read on Explorer only, nothing there changed). On the box the folder's
  listing (llama_run.sbatch's LLAMA_LIST method) is d9c4ef4864247fa3b2d1facfa12e04ae99be21b2d78cf24b01c9cc26edb5ded3,
  equal to the locked llama_listing.
- 2026-12-21 11:49 EST: job 60000016 (hashes, OUT /scratch/saharoy.d/evid/held/hashes_before42) FAILED in 0:00 at the
  locked script's OUT check (it takes only hashes_before or hashes_after); nothing was hashed.
- 2026-12-21 11:51 EST: hand check, outside Slurm, with hashes_run.sbatch's own method for its llama line: the box's
  Llama content hash is c4666171a7f1b09624ae0a748a03a119424f3ee6a20d3239c338c6d54c4d1f6f, equal to the locked llama.
- 2026-12-21 12:02 EST: amendment 4.2 fixed at 12:00:41 (a1d6f23, lcd_amend42.json 654b7b3); pushed with the author's
  go at 12:02. Submitted on the box through lcd_submit.py: llama 44-46 (60000017-60000019), whole 71-72
  (60000020-60000021). The three Llama jobs FAILED in 0:06 each (12:02:21-12:02:39), before any update: the locked
  code (models.resolve) fetches Llama-3.1-8B-Instruct from the Hub at the pinned revision 0e9e39f2 into
  HF_HOME=/scratch/$USER/evid/cache/hf, the gated repository refused it (401), and no token is in that HF_HOME. Each
  is an attempt (section 6): each Llama part has one attempt left. The same holds on Explorer: its HF_HOME
  (/scratch/saharoy.d/evid/cache/hf) holds no token either, and lcd_submit.py passes jobs only LCD_SEED, LCD_OUT and
  PYTHON, so EVIDENCE_MODELS (models.resolve's local-copy route) never reaches a job on either machine. The whole
  runs (Qwen, a public repository, already in that cache) are not affected.
- 2026-12-21 12:42 EST: with the author's go ("Yes you can copy the hf tokens"), the token file from Explorer's
  ~/.cache/huggingface was copied to the box's HF_HOME (/scratch/saharoy.d/evid/cache/hf/token, mode 600), Explorer to
  the box directly, checked by checksum and never displayed; it is deleted before the box is ended. A check outside
  Slurm with the Llama job's settings (PATH, LC_ALL, PYTHONPATH, HF_HOME, XDG_CACHE_HOME; the locked interpreter;
  models.resolve) fetched the pinned revision 0e9e39f2 into that HF_HOME. Every file it fetched equals the checked
  local copy by SHA-256 (config.json, generation_config.json, the four safetensors, model.safetensors.index.json,
  special_tokens_map.json, tokenizer.json, tokenizer_config.json), except original/params.json, which the local copy
  lacks and the model's loading does not read.
- 2026-12-21 12:45 EST: llama 44-46 resubmitted through lcd_submit.py (60000023-60000025): the last attempt of each part.
- 2026-12-21 12:45 EST to 2026-12-22 03:22 EST: every box part COMPLETED (continuations after TIMEOUT at the 8-hour
  limit as section 6 allows): short 51-53, more64 61-63, heat05 64-66, heat07 67-69 (amendment 4.1); llama 44-46
  and whole 71-73 (amendment 4.2). The record is submissions_lambda.jsonl.
- 2026-12-22 03:23 EST: job 60000032 (hashes, OUT H/hashes_after) COMPLETED in 2:03. qwen, llama, code, qwen_listing
  and llama_listing equal the locked values; environment does NOT: the folder holds 285 files more than at the lock,
  all of them networkx bytecode caches (lib/python3.11/site-packages/networkx/**/__pycache__/*.pyc), written by
  Python at 2026-12-21 13:17 EST while the study's jobs ran (the box's copy of the environment is writable; nothing
  else wrote there). The 28,484 files of the environment as copied from Explorer are all unchanged (sha256sum -c
  against the list made on Explorer), none is missing, and the hashes script's own environment hash taken over those
  files alone is 1fc35d398656fe7184f83a8482a58ac1eb98d8b91a358d2a62111b5ddc7ddc12, the locked value. The lists (the
  extra files with their times, sizes and SHA-256, and the whole folder's SHA-256 list now) are kept with the box's
  outputs. How the reading treats this is not yet decided; it is recorded here as found.
- 2026-12-22 03:28 EST: the box's export (lcd_read.SACCT_COMMAND) written as H/sacct_lambda.txt (66 jobs, all on lam1).
  The Hugging Face token deleted from the box.
- 2026-12-22 03:30-03:33 EST: Explorer's login nodes did not answer (ssh timed out), so the box's outputs (113 files:
  the 18 parts, hashes_before, hashes_after, sacct_lambda.txt; 254 MB as one tar) and the environment lists were copied
  to the author's machine and checked there file by file against SHA-256 lists made on the box (all 113 equal), with
  the box's job logs and slurm.conf. They go into Explorer's H when Explorer answers, checked again there.
- 2026-12-22 03:34 EST: the box terminated (lambda-cloud term; launched 2026-12-21 00:31 EST, about 27 hours).

## 2026-12-22 11:38 EST — box outputs in Explorer's H; Explorer's environment listing

- The archive reached Explorer in 2 MB pieces (each checked by SHA-256 on arrival) and was reassembled in ~/lam_stage/pull: box_outputs.tar, envcheck.tar and box_outputs_files.sha256 all pass pull.sha256.
- Extracted afresh under /scratch: all 113 files pass box_outputs_files.sha256. The same 113 already lie in H=/scratch/saharoy.d/evid/held (hashes_before and hashes_after under the names lambda_hashes_before and lambda_hashes_after) and pass the same list with those two folders renamed. H also holds lambda_envcheck_after/ (env_now.sha256 and extra_files.txt), each byte-equal to the archive's copy. The temporary extraction was deleted.
- Explorer's environment (read only): its file list equals the box's env_now list minus the 285 extra paths (28,484 files). Only the column split on four names with spaces differed. networkx has no __pycache__ on Explorer. The environment is writable by this account, so a later Explorer job that imports networkx could write the same bytecode; Explorer's hashes-after is read under amendment 4.3's rule, with its own envcheck if its environment line differs.
- 2026-12-22 11:39 EST: Explorer's environment hashed read only on a login node with the hashes job's own command: 1fc35d398656fe7184f83a8482a58ac1eb98d8b91a358d2a62111b5ddc7ddc12, the locked value (28,484 files; no .pyc newer than H/hashes_before/hashes.txt).

## 2026-12-22 11:52 EST — amendment 4.3 locked

- The author's go (Tue 12-22): "yes write amendment 4.3 and lock it". Written in protocol/v4/amend43/ (PROTOCOL.md section 7.10), commit 8a119ed; locked at 2026-12-22T11:52:37-05:00 (lcd_amend43.json, commit a8ac9d7). No held-out outcome had been read.
- Tests: 710 of 710 pass; the 85 expected outputs byte-identical; 4.1's and 4.2's 16 Lambda cases give the same sets and byte-identical output under 4.2's reader (TEST_OUTPUT_compare42.txt).
- On the box's real files (lambda_envcheck_after/, the archived copy), env_allow passes with 285 bytecode caches allowed, and refuses the same files against any other locked value.

## 2026-12-22 13:51 EST — an audit of the campaign before the reading (read only; no score opened)

- An independent check, outside the reader, run on Explorer as CPU job 12819412 (name audit-v4, from $HOME, not a study job). Inputs: both records, Explorer's export taken now and the box's sacct_lambda.txt, the lock bundle and 4.1's and 4.2's records. It opened only the written-files lists, configs, the names of eval files and steps.jsonl's line counts; no eval, sample or step content.
- All 39 planned parts end in a COMPLETED job with exit 0:0 on the planned machine: 21 on Explorer, 18 on the box. Attempts are at most 3. Every earlier job is a TIMEOUT at the part's limit (a continuation), a job cancelled while queued, or a FAILED job with 0 minutes. llama 44-46 each used all 3 attempts (an Explorer job cancelled while queued, a FAILED box job with the 401 error, then the run). No part ran on both machines, and no box job of llama or whole was submitted before 4.2.
- Every recorded job is in its export with the study's name and working folder. Every study job in either export submitted after the lock is recorded. Each one's --export is LCD_SEED,LCD_OUT,PYTHON only, its script's SHA-256 is the lock bundle's, its time limit and output path are the planned ones, and Explorer's GPU jobs carry --constraint=a100@80g; box jobs ran on lam1.
- Each part has its completed job's written-files list. Every listed file is present with that SHA-256, and no file in a run folder is on no list. Run folders hold config.json with the planned seed, the done marker and the planned updates (outcome, llama and whole: steps 100, evals 0000-0100; short: steps 16, eval 0000; measuring runs: steps 16).
- Hashes: Explorer's before (12740006) and the box's before (60000000) each ended before their machine's first run job; the box's after (60000032) followed its last run. Explorer's after and the rescoring job (12815554, running) are still to come.
- Issues found: 0. The output is kept with the paper's private archive (AUDIT.txt).

## 2026-12-22 14:27 EST — end of the runs on Explorer: rescoring, hashes after, export, the reading folder's manifest

- Rescoring job 12815554 (section 7.5; short partition, d0014): submitted 11:56 EST, COMPLETED 14:00:55 in 2:01:54, exit 0:0. The agreement file reports 191,557 of 191,634 replies agreeing with the in-run scores, and no run not done. The reader reports this figure; it is not a check that can void the test.
- Hashes after the runs, job 12819946 (section 7.6): submitted 14:02, after every other held-out job had ended; COMPLETED 14:07:53 in 3:19. qwen, llama, code, qwen_listing and llama_listing equal the locked values. The environment line is a5332c4a..., the same value as the box's job 60000032. At 11:39 EST the environment hashed to the locked value (entry above). Between then and this job, 285 networkx bytecode caches were written into Explorer's environment, at 13:08:21-25 EST by this account. My only job running then was the rescoring job, so its imports most likely wrote them. Explorer's envcheck_after/ in H, made with the hashes job's own command at 14:13-14:22, is byte-identical to the box's lambda_envcheck_after/: env_now.sha256 (28,769 lines, hashing to a5332c4a...) and extra_files.txt (the same 285 paths). env_allow (amendment 4.3), run on it on Explorer, allows 285 caches; so the config names both envchecks.
- Export (section 7.6's command) at 14:23: H/sacct_held.txt, 1,368 lines.
- The reading folder H: the locked inputs copied from the lock commit's files (each SHA-256 checked; they equal LOCKED and the lock bundle), the record C/submissions.jsonl, which equals icml-runs-v4's last committed version b025a29, and the box's record. H is a git repository that replays the 41 committed versions of the two records, then one commit with the config and manifest. Config sha256 a5b85eccd6a24597774d0960531038d31de82c0d3f5c93635e7c1b88d0698a53. Manifest sha256 f2ebbfba0d8afbce4cc95a0cb331d490ef561ed4d5ee86da21e28e5e46aec69e, 407 files. **Manifest commit f4668eed0e9a9faf83aa4ac07e6c40c8f72644ae** (14:27:07 EST), backed up privately as code-backup/v4-manifest. The config adds timestamp, rescore, "lambda" (with amendment42) and "amendment43" ({record lcd_amend43.json, envcheck {lambda_after: lambda_envcheck_after, after: envcheck_after}}) to the locked config.
- Jobs after the export, not study jobs and in no export the reader reads: 12820776 (lcd-manifest, the manifest's hashing). Before it, in the export: 12819412 (audit-v4, from $HOME).

## 2026-12-22 14:43 EST — the reading (section 7.7)

- Reader: protocol/v4/amend43/lcd_read.py (sha256 07bcb0d4...), with lcd_c.py (1310c7eb..., the lock's), staged on Explorer as /scratch/$USER/evid/reader43. srun job 12820947 (lcd-reader, from $HOME): test_reader.py --compare passed (710 of 710, the 85 expected outputs byte-identical), then lcd_read.py on H's config at the manifest commit f4668eed. Status read, exit 0; lcd_read.log has the start (14:42:13) and end (14:43:03) lines; output sha256 d455c0fd....
- An earlier srun job, 12820915 (14:29), never reached the reader: the staging tar from the Mac carried 128 AppleDouble "._*" files, and test_reader's job-script check stopped on one (UnicodeDecodeError), so the && never ran lcd_read.py and lcd_read.log was not yet written. The ._ files were deleted and the staged files checked equal to the committed ones by SHA-256 (TEST_compare_try0_appledouble.txt keeps that output). This is the protocol's one reading.
- Its output is protocol/v4/reading/READING.txt, unedited.
