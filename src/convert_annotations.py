import pandas as pd
import numpy as np
import cv2
import os

def rle_to_mask(rle, shape):
    """Convert RLE string to binary mask"""
    s = rle.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
    starts -= 1
    ends = starts + lengths
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
    return mask.reshape(shape, order='F')

def mask_to_yolo_bbox(mask, img_w, img_h):
    """Convert binary mask to YOLO bbox format: class x_center y_center width height (normalized)"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 3 or h < 3:  # filter noise
            continue
        x_center = (x + w / 2) / img_w
        y_center = (y + h / 2) / img_h
        boxes.append((x_center, y_center, w / img_w, h / img_h))
    return boxes

# Load train.csv, iterate images, generate YOLO .txt label files
df = pd.read_csv("data/data/severstal/train.csv")
os.makedirs("data/data/severstal/labels", exist_ok=True)

for img_id, group in df.groupby("ImageId"):
    img_path = f"data/data/severstal/train_images/{img_id}"
    img = cv2.imread(img_path)
    if img is None:
        continue
    h, w = img.shape[:2]
    label_lines = []
    for _, row in group.iterrows():
        if pd.isna(row["EncodedPixels"]):
            continue
        class_id = int(row["ClassId"]) - 1  # YOLO classes are 0-indexed
        mask = rle_to_mask(row["EncodedPixels"], (h, w))
        boxes = mask_to_yolo_bbox(mask, w, h)
        for box in boxes:
            label_lines.append(f"{class_id} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
    if label_lines:
        label_file = img_id.replace(".jpg", ".txt")
        with open(f"data/data/severstal/labels/{label_file}", "w") as f:
            f.write("\n".join(label_lines))

print("Conversion done.")
