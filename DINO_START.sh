#!/bin/bash
set -e

WORKDIR="$HOME/IROC_CV/"
echo "Navigating to $WORKDIR..."
cd "$WORKDIR" || { echo "Directory not found! Exiting."; exit 1; }

PYTHON_EXEC="/home/gourav/.pyenv/shims/python3"

# --- DYNAMIC FLIGHT FOLDER SELECTION ---
# If an argument is passed (like from the Jetson), use it.
if [ -n "$1" ]; then
    FLIGHT_FOLDER="$1"
else
    # If run manually, find the newest flight directory in the arena folder
    echo "No folder argument provided. Searching for the newest flight in arena/..."
    # ls -td sorts by time (newest first). head -1 grabs the top result.
    FLIGHT_FOLDER=$(ls -td arena/flight__* 2>/dev/null | head -1 | xargs -n 1 basename)
    
    if [ -z "$FLIGHT_FOLDER" ]; then
        echo "Error: No flight folders found in arena/!"
        exit 1
    fi
fi

echo "====================================="
echo "Target Flight: arena/$FLIGHT_FOLDER"
echo "====================================="
# 2. GENERATE A UNIQUE TIMESTAMP FOR THIS RUN (Format: YYYYMMDD_HHMMSS)
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 3. DEFINE UNIQUE OUTPUT FOLDERS AND FILES
DETECTIONS_DIR="test_flight_detections_$TIMESTAMP"
CLASSIFICATIONS_DIR="test_flight_classifications_$TIMESTAMP"
ROIS_FILE="test_flight_rois_$TIMESTAMP.json"

echo "====================================="
echo "Target Flight: $TARGET_DIR"
echo "Output Detections: $DETECTIONS_DIR"
echo "Output Classifications: $CLASSIFICATIONS_DIR"
echo "====================================="

echo "--- Cleaning up intermediate files ---"
# Clear out the intermediate processed folder so old images don't contaminate the run.
# We don't need to timestamp this one since it's just temporary resized images.
rm -rf test_flight_processed/*
mkdir -p test_flight_processed

echo "--- Starting Preprocessing ---"
$PYTHON_EXEC classic_preprocess.py --dir "arena/$FLIGHT_FOLDER" --out_dir test_flight_processed/
$PYTHON_EXEC classic_preprocess.py --dir test_flight_references --out_dir test_flight_references_processed/
$PYTHON_EXEC classic_preprocess.py --dir test_flight_bg/ --out_dir test_flight_bg_processed/

echo "--- Building Background Bank ---"
$PYTHON_EXEC roi_detector.py build-background \
    --background_dir test_flight_bg_processed/ \
    --out test_flight_bg_embed

echo "--- Running ROI Detection ---"
$PYTHON_EXEC roi_detector.py detect \
    --query_dir test_flight_processed/ \
    --background_bank test_flight_bg_embed.npz \
    --out_dir "$DETECTIONS_DIR" \
    --rois_out "$ROIS_FILE"

echo "--- Cropping and Classifying ---"
$PYTHON_EXEC crop_classify.py \
    --rois_json "$ROIS_FILE" \
    --image_dir test_flight_processed/ \
    --ref_dir test_flight_references_processed/ \
    --background_bank test_flight_bg_embed.npz \
    --out_dir "$CLASSIFICATIONS_DIR"

echo "--- Pipeline completed successfully! ---"
echo "Your results are saved in:"
echo "  - Detections:      $DETECTIONS_DIR/"
echo "  - Classifications: $CLASSIFICATIONS_DIR/"
echo "  - ROI Data:        $ROIS_FILE"