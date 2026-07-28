import pandas as pd
import os
import cv2

CSV_PATH = "train_bboxes.csv"
IMAGE_DIR = "images/train"
LABEL_DIR = "labels/train"

os.makedirs(LABEL_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

class_map = {
    "bolt": 0,
    "locatingpin": 1,
    "nut": 2,
    "washer": 3
}

for image_name, group in df.groupby("image_name"):
    img_path = os.path.join(IMAGE_DIR, image_name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    h, w, _ = img.shape
    label_path = os.path.join(LABEL_DIR, image_name.replace(".png", ".txt"))

    with open(label_path, "w") as f:
        for _, row in group.iterrows():
            cls = class_map[row["class"]]
            x_min, y_min, x_max, y_max = row["x_min"], row["y_min"], row["x_max"], row["y_max"]

            x_center = ((x_min + x_max) / 2) / w
            y_center = ((y_min + y_max) / 2) / h
            bw = (x_max - x_min) / w
            bh = (y_max - y_min) / h

            f.write(f"{cls} {x_center} {y_center} {bw} {bh}\n")

print("✅ Labels created successfully")
