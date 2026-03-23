# path: cleaner.py

import os
import cv2


def clean_dataset(root):
    removed = 0

    for cls in os.listdir(root):
        path = os.path.join(root, cls)

        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)

            img = cv2.imread(img_path)

            # ❌ remove corrupted images
            if img is None:
                os.remove(img_path)
                removed += 1
                continue

            # ❌ remove tiny images
            h, w = img.shape[:2]
            if h < 50 or w < 50:
                os.remove(img_path)
                removed += 1

    print(f"Removed {removed} bad images")