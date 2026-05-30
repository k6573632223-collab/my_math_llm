#!/bin/bash
# Restart ModelA training from latest checkpoint with nohup
cd /Users/ericke/my_math_llm
nohup python3 scripts/retrain_modelA_2more_epochs.py > logs/modelA_retrain_20260517.log 2>&1 &
echo "PID: $!"
