import numpy as np
import cv2
import os
import tifffile as tiff
from tqdm import tqdm
from roifile import ImagejRoi

input_dir = "./ROI"
output_dir = "./masks"
image_ext = ".tif"

os.makedirs(output_dir, exist_ok=True)

list_roi = [f for f in os.listdir(input_dir) if f.endswith(".zip")]
for f in tqdm(list_roi, desc="Creating segemntation masks..."):

    # File names
    basename = f.split(".")[0]
    roi_path = os.path.join(input_dir, f)
    image_path = os.path.join(input_dir, basename + image_ext)
    mask_path = os.path.join(output_dir, basename + "_mask.tif")

    # Error handeling
    if not os.path.exists(image_path):
        raise FileExistsError(f"File {f} has not been found.")

    # Init mask
    img = tiff.imread(image_path)
    image_shape = (img.shape[0], img.shape[1])  
    mask = np.zeros(image_shape, dtype=np.uint16)

    # Read ROI
    rois = ImagejRoi.fromfile(roi_path)

    # Create labels
    for idx, roi in enumerate(rois, start=1):
        coords = roi.coordinates()
        coords = np.round(coords).astype(np.int32)
        cv2.fillPoly(mask, [coords], idx)

    # Save
    tiff.imwrite(mask_path, mask)
    
print("Masks successfully created.")