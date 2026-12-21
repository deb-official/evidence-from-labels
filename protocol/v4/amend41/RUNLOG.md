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
