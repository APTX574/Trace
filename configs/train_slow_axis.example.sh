#!/usr/bin/env bash
set -euo pipefail

# Note: this example calls train_slow_meld.py (MELD slow head), whose defaults
# are --max-pixels 100352 --prev-max-pixels 100352. The StreamMER/paper slow
# recipe (training/train_slow_track.py + run_slow_batch.py) uses
# --fps 2 --max-pixels 224*126=28224 (36 video tokens per frame). Pass those
# values explicitly if you need the StreamMER resolution.

PYTHONPATH=open/training python open/training/train_slow_meld.py \
  --model-path /path/to/qwen-omni \
  --train-states-jsonl /path/to/train_states.jsonl \
  --val-states-jsonl /path/to/val_states.jsonl \
  --test-states-jsonl /path/to/test_states.jsonl \
  --output-dir /path/to/outputs/slow_axis \
  --labels neutral,anger,anxiety,sadness,joy,surprise,embarrassment \
  --video-key video_path \
  --context-mode prev_current_next \
  --require-previous-video true \
  --require-next-video true \
  --slow-output-fields reason,new_summary \
  --num-train-epochs 5 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 4 \
  --learning-rate 2e-5
