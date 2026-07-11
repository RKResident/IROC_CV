stage_1 rois contains detected regions of interest. Since  
direct segmentation + classification isn't working well enough,  
my plan is to try first identifying ROIs and then cropping + reidentifying.  
or later planning a path over detected ROIs (after filtering)  
and capturing better quality images for detection.

localized_<something> are folders containing segmentation results  
with different approaches.

reference imgs are in iroc_new_references, query imgs in iroc_new_queries.

background image refs used for staeg1 rois are in background_images

# UPDATED BELOW

Bunch of different folders and files, here's the guide to them:  
(ROI = region of interest)

## The python files

### iroc.py
Contains utilities.

### roi_detector.py
Script to generate background embeddings from background images  
and then detect rois.

Need to run twice with different modes, see code section  
with argparse for details on how to run.

### crop_classify.py
Script to take rois, crop features and classify.

Check argparse for details on how to run.

### classic_preprocess.py
Script to whiten and CLAHE any images passed to the model, important.

Run this on directories before passing images.

---

## JSON and NPZ files

All the json files have different iterations' detected roi bounding boxes.

All the npz files have different iterations' background embedding cluster centers.

---

## Folders

- Anything with `background` in it: has background images.
- Anything with `detections` in it: has visualization of detected ROIs.
- Anything with `classifications` in it: has classified ROIs visualizations.

---

Also, stuff with dino8 were an attempt to use an older model with a smaller patch size

## Example: Run from Start

Example to run from start on `test_flight` with references in `test_flight_references`.

(If wanna run on own data, ensure labels are in same format as datasets here.)

```bash
python3 classic_preprocess.py --dir test_flight/ --out_dir test_flight_processed/

python3 classic_preprocess.py --dir test_flight_references --out_dir test_flight_references_processed/

python3 classic_preprocess.py --dir test_flight_bg/ --out_dir test_flight_bg_processed/

python3 roi_detector.py build-background \
    --background_dir test_flight_bg_processed/ \
    --out test_flight_bg_embed

python3 roi_detector.py detect \
    --query_dir test_flight_processed/ \
    --background_bank test_flight_bg_embed.npz \
    --out_dir test_flight_detections \
    --rois_out test_flight_rois.json

python3 crop_classify.py \
    --rois_json test_flight_rois.json \
    --image_dir test_flight_processed/ \
    --ref_dir test_flight_references_processed/ \
    --background_bank test_flight_bg_embed.npz \
    --out_dir test_flight_classifications/
```