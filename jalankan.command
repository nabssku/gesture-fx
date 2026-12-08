#!/bin/zsh
cd "${0:A:h}"
start=$(date +%s)
.venv/bin/python gesture_fx.py 2> >(grep -vE "I0000|W0000|inference_feedback|gl_context|All log messages" >&2) | tee run.log
echo "durasi: $(( $(date +%s) - start )) dtk" | tee -a run.log
