#!/usr/bin/env bash
# RASID ONE · Double Dose week-1 studio job (owner-approved 2026-12-12, cap $10)
# Runs on a RunPod GPU pod. Inputs: public CDN photos. Outputs: PUT to presigned URLs in env OUT_1..OUT_6, OUT_LOG.
set -u
export HF_HOME=/workspace/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p /workspace/job && cd /workspace/job
LOG=/workspace/job/log.txt
log(){ echo "$(date -u +%H:%M:%S) $*" | tee -a "$LOG"; }
pushlog(){ [ -n "${OUT_LOG:-}" ] && curl -s -o /dev/null -w "log->%{http_code}\n" -X PUT -H "Content-Type: application/octet-stream" --data-binary @"$LOG" "$OUT_LOG" || true; }

log "start $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
pip install -q -U pip >/dev/null 2>&1
pip install -q -U "git+https://github.com/huggingface/diffusers" transformers accelerate safetensors pillow hf_transfer >> "$LOG" 2>&1
log "deps ok"; pushlog

B=https://d2ol7oe51mr4n9.cloudfront.net/user_3Kh2GRIjOQKu6gMTNgbdmgBAiWd
for id in d9a11971-7e1b-405c-9d1e-b56619b2dab8 1febd11e-f8a0-4e0a-b4a9-45fd9ea1e4f7 a46450a7-957f-4096-8f73-172a2361ddfc cb4b96e3-5681-4736-95bc-e531c0e07a24 9e4bbfd0-73c1-4ce1-9784-1b4f9450abe5 39739e39-4abe-4613-8abf-8bcfa7e6ad86; do
  curl -sL -o "in_${id:0:8}.jpg" "$B/$id.jpg"
done
log "inputs: $(ls in_*.jpg | wc -l)"; pushlog

curl -sL -o gen.py https://raw.githubusercontent.com/mostafa14789/rasid-one-app/main/jobs/dd-w1/gen.py
python3 gen.py >> "$LOG" 2>&1
log "gen exit=$?"; pushlog
log "done"
