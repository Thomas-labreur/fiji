import numpy as np
import cv2
import os
import tifffile as tiff
from skimage.io import imread
from tqdm import tqdm
from roifile import ImagejRoi

input_dir = "tag"
image_ext = ".png"

for name in tqdm(os.listdir(input_dir), desc="Creating segemntation masks..."):

    # File names
    folder = os.path.join(input_dir, name)
    roi_path = next(
        (os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".zip")),
        None
    )
    if roi_path:
        print(roi_path)
        image_path = os.path.join(folder, name + image_ext)
        mask_path = os.path.join(folder, name + "_mask.tif")

        # Error handeling
        if not os.path.exists(image_path):
            raise FileExistsError(f"File {image_path} has not been found.")

        # Init maskn
        img = imread(image_path)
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