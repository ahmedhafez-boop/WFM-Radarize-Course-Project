#!/usr/bin/env bash
source /opt/ros/noetic/setup.bash
set -u
REPO=/mnt/c/Users/danis/Downloads/Ahmed/radarize_ae
DATA=/mnt/c/Users/danis/Downloads/Ahmed/Radarize\ dataset/data/all
LOG=/mnt/c/Users/danis/Downloads/Ahmed/radarize_preprocessing.log

cd "$REPO"
export PYTHONPATH=.:/opt/ros/noetic/lib/python3/dist-packages

echo "Started $(date -Is)" >> "$LOG"
for bag in "$DATA"/*.bag; do
    npz="${bag%.bag}.npz"
    if [ -f "$npz" ]; then
        echo "SKIP $bag (already converted)" >> "$LOG"
        continue
    fi
    echo "START $bag $(date -Is)" | tee -a "$LOG"
    if python3 tools/create_dataset.py --cfg=configs/default.yaml --bag_path="$bag" >> "$LOG" 2>&1; then
        echo "DONE $bag $(date -Is)" | tee -a "$LOG"
    else
        echo "FAILED $bag $(date -Is)" | tee -a "$LOG"
    fi
done
echo "Finished $(date -Is)" | tee -a "$LOG"
