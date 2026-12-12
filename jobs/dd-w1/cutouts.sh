#!/usr/bin/env bash
# RASID ONE · Double Dose cutout library job (owner-approved 2026-12-12, within the $10 cap)
set -u
export HF_HOME=/workspace/hf
export HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p /workspace/job && cd /workspace/job
LOG=/workspace/job/log.txt
: > "$LOG"
( cd /workspace/job && python3 -m http.server 8000 >/dev/null 2>&1 ) &
log(){ echo "$(date -u +%H:%M:%S) $*" >> "$LOG"; }
log "cutouts v2 start $(nvidia-smi --query-gpu=name --format=csv,noheader)"
TV=$(python3 -c "import torch;print(torch.__version__.split('+')[0])")
pip install --no-cache-dir -U "torch==$TV" transformers accelerate safetensors pillow scipy >> "$LOG" 2>&1
log "deps exit=$?"
B=https://d2ol7oe51mr4n9.cloudfront.net/user_3Kh2GRIjOQKu6gMTNgbdmgBAiWd
for id in 9cb313a5-ce50-4b61-81fd-d0cdc07eca01 dcc5ba97-3768-4510-9724-fde10a6bd345 6c4136d5-58f8-4208-8805-102b0544a56d 4c074093-f983-4b91-a669-6dd9eeefeac5 2c83da21-0dd6-4970-a2c5-e592d06703b2 e21eae8b-7ef5-4257-b2b5-7aaff22e7269 d75a475a-661d-4d05-8b9d-b175e31ddf07 a5fc6c9a-a474-4991-a49d-480143314edf 6ab23657-ba2d-4ae0-b93e-9900824286a0; do
  curl -sL -m 180 -o "in_${id:0:8}.jpg" "$B/$id.jpg"; log "in ${id:0:8} $(stat -c %s in_${id:0:8}.jpg 2>/dev/null)"
done
curl -sL -m 60 -o cutouts.py "https://raw.githubusercontent.com/mostafa14789/rasid-one-app/main/jobs/dd-w1/cutouts.py?v=2"
python3 cutouts.py >> "$LOG" 2>&1
log "gen exit=$?"
log "done"
