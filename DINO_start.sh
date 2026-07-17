#!/bin/bash
set -e

<<<<<<< HEAD
WORKDIR="/home/gourav/IROC_CV"
=======
# Define the working directory
WORKDIR="$HOME/IROC_CV"
>>>>>>> 3fd2aa9e452fe123fb212312d206f6a1fb458cc5

echo "Navigating to $WORKDIR..."
cd "$WORKDIR" || { echo "Directory not found! Exiting."; exit 1; }

# Hardcoding the exact venv Python that contains OpenCV
PYTHON_EXEC="/home/gourav/venv-ardupilot/bin/python3"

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

echo "--- Starting Preprocessing ---"
# Changed from test_flight/ to arena/$FLIGHT_FOLDER/
$PYTHON_EXEC classic_preprocess.py --dir "arena/$FLIGHT_FOLDER/" --out_dir test_flight_processed/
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
    --out_dir test_flight_detections \
    --rois_out test_flight_rois.json

echo "--- Cropping and Classifying ---"
$PYTHON_EXEC crop_classify.py \
    --rois_json test_flight_rois.json \
    --image_dir test_flight_processed/ \
    --ref_dir test_flight_references_processed/ \
    --background_bank test_flight_bg_embed.npz \
    --out_dir test_flight_classifications/

echo "--- Pipeline completed successfully! ---"
