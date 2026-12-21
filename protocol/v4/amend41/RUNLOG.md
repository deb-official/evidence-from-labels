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
