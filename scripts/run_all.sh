#!/usr/bin/env bash
# Runs every experiment (2-core CPU: about 2.5 h - the Penn-Fudan evaluation of 8 models and the two trainings).
set -e
cd "$(dirname "$0")/.."
[ -d data/PennFudanPed ] || python tools/download_pennfudan.py
[ -d data/shapes/masks ] || python tools/make_synthetic_dataset.py --out data/shapes
python scripts/01_deeplabv3_handout.py
python scripts/02_pretrained_on_pennfudan.py
python scripts/03_finetune_deeplab_shapes.py
python scripts/04_mask_rcnn.py
[ -d data/blue_marker ] && python scripts/06_own_dataset_blue_marker.py
python scripts/05_make_figures.py
