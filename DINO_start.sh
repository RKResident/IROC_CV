#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Define the working directory
WORKDIR="/home/gourav/IROC_CV"

echo "Navigating to $WORKDIR..."
cd "$WORKDIR" || { echo "Directory not found! Exiting."; exit 1; }

echo "--- Starting Preprocessing ---"
python3 classic_preprocess.py --dir test_flight/ --out_dir test_flight_processed/
python3 classic_preprocess.py --dir test_flight_references --out_dir test_flight_references_processed/
python3 classic_preprocess.py --dir test_flight_bg/ --out_dir test_flight_bg_processed/

echo "--- Building Background Bank ---"
python3 roi_detector.py build-background \
    --background_dir test_flight_bg_processed/ \
    --out test_flight_bg_embed

echo "--- Running ROI Detection ---"
python3 roi_detector.py detect \
    --query_dir test_flight_processed/ \
    --background_bank test_flight_bg_embed.npz \
    --out_dir test_flight_detections \
    --rois_out test_flight_rois.json

echo "--- Cropping and Classifying ---"
python3 crop_classify.py \
    --rois_json test_flight_rois.json \
    --image_dir test_flight_processed/ \
    --ref_dir test_flight_references_processed/ \
    --background_bank test_flight_bg_embed.npz \
    --out_dir test_flight_classifications/

echo "--- Pipeline completed successfully! ---"