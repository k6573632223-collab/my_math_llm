#!/bin/bash
# Phase 2: Sequential retraining — single process, no wrappers
set -e
cd /mnt/c/my_math_llm
rm -f logs/phase2/modelA_train.log logs/phase2/modelB_train.log

echo "===== Phase 2a: Model A (parse) ====="
date
python3 -u training/train_modelA_qwen.py 2>&1 | tee logs/phase2/modelA_train.log
echo "Model A done at $(date)"

echo ""
echo "===== Phase 2b: Model B (solve) ====="
date
python3 -u training/train_modelB_qwen.py 2>&1 | tee logs/phase2/modelB_train.log
echo "Model B done at $(date)"

echo ""
echo "===== Phase 2 Complete — Running Evaluation ====="
python3 eval_pipeline_v2.py 2>&1 | tee logs/phase2/eval_final.log
