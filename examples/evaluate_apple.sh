#!/usr/bin/env bash
# Evaluate one CMAP object with Allegro, then browse the saved grasps.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-output/apple}"
python evaluate.py +evaluation.dataset=cmap \
    '+evaluation.robot_names=[allegro]' \
    'dataset.debug_object_names=[contactdb+apple]' \
    "+evaluation.output_dir=$output"
python -m visualization.vis_validation "$output"
