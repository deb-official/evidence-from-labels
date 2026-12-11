#!/bin/bash
# Copies src/, slurm/ and the run lists to <host>:<folder>/<code id>, so that runs of different versions never share files.
#   slurm/deploy.sh <host> <folder>
set -euo pipefail
cd "$(dirname "$0")/.."
id=$(PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python3 -c 'import evidence; print(evidence.code_id())')
tar --no-xattrs --exclude='__pycache__' -czf - src slurm protocol/runs.tsv protocol/explore | ssh -o BatchMode=yes "$1" "mkdir -p '$2/$id/logs' && tar -xzf - -C '$2/$id'"
echo "$2/$id"
