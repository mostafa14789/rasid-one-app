#!/usr/bin/env bash
# RASID ONE · Double Dose week-1 studio job v3 (owner-approved 2026-12-12, cap $10)
# Runs on a RunPod GPU pod. Inputs: public CDN photos. Outputs: PUT to presigned URLs in env OUT_1..OUT_6, OUT_LOG.
set -u
export HF_HOME=/workspace/hf
export HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p /workspace/job && cd /workspace/job
LOG=/workspace/job/log.txt
: > "$LOG"
# live log over the pod http proxy (port 8000)
( cd /workspace/job && python3 -m http.server 8000 >/dev/null 2>&1 ) &
log(){ echo "$(date -u +%H:%M:%S) $*" >> "$LOG"; }
pushlog(){ [ -n "${OUT_LOG:-}" ] && curl -s -m 30 -o /dev/null -X PUT -H "Content-Type: application/octet-stream" --data-binary @"$LOG" "$OUT_LOG" || true; }
# background heartbeat: push the log every 45s with disk/GPU info
( while true; do sleep 45; echo "$(date -u +%H:%M:%S) hb hf=$(du -sh /workspace/hf 2>/dev/null | cut -f1) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null)" >> "$LOG"; pushlog; done ) &
HB=$!

log "v3 start $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) py=$(python3 -V) torch=$(python3 -c 'import torch;print(torch.__version__, torch.cuda.is_available())' 2>&1)"
pushlog
TV=$(python3 -c "import torch;print(torch.__version__.split('+')[0])")
pip install --no-cache-dir -U "torch==$TV" diffusers transformers accelerate safetensors pillow >> "$LOG" 2>&1
log "deps exit=$? torch=$(python3 -c 'import torch;print(torch.__version__, torch.cuda.is_available())' 2>&1)"
pushlog

B=https://d2ol7oe51mr4n9.cloudfront.net/user_3Kh2GRIjOQKu6gMTNgbdmgBAiWd
for id in d9a11971-7e1b-405c-9d1e-b56619b2dab8 1febd11e-f8a0-4e0a-b4a9-45fd9ea1e4f7 a46450a7-957f-4096-8f73-172a2361ddfc cb4b96e3-5681-4736-95bc-e531c0e07a24 9e4bbfd0-73c1-4ce1-9784-1b4f9450abe5 39739e39-4abe-4613-8abf-8bcfa7e6ad86; do
  curl -sL -m 180 -o "in_${id:0:8}.jpg" "$B/$id.jpg"; log "in ${id:0:8} $(stat -c %s in_${id:0:8}.jpg 2>/dev/null)"
done
pushlog

curl -sL -m 60 -o gen.py "https://raw.githubusercontent.com/mostafa14789/rasid-one-app/main/jobs/dd-w1/gen.py?v=2"
log "gen.py $(wc -c < gen.py) bytes"
python3 gen.py >> "$LOG" 2>&1
log "gen exit=$?"
log "done"
pushlog
kill $HB 2>/dev/null
