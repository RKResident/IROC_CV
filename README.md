stage_1 rois contains detected regions of interest. Since 
direct segmentation + classification isn't working well enough,
my plan is to try first identifying ROIs and then cropping + reidentifying.
or later planning a path over detected ROIs (after filtering)
and capturing better quality images for detection.

localized_<something> are folders containing segmentation results
with different approaches.

reference imgs are in iroc_new_references, query imgs in iroc_new_queries.

background image refs used for staeg1 rois are in background_images