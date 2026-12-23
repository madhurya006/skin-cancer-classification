"""OpenCV preprocessing views shown next to each prediction."""
from pathlib import Path

import cv2
import numpy as np

SHARPEN_KERNEL = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])


def save_preprocessing_views(image_path: Path, out_dir: Path, stem: str) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        return {}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Otsu picks the threshold per image instead of a fixed 128
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(blurred, 50, 150)
    sharpened = cv2.filter2D(image, -1, SHARPEN_KERNEL)

    views = {
        "Grayscale": gray,
        "Lesion mask (Otsu)": mask,
        "Edges (Canny)": edges,
        "Sharpened": sharpened,
    }
    names = {}
    for i, (title, img) in enumerate(views.items()):
        name = f"{stem}_view{i}.jpg"
        cv2.imwrite(str(out_dir / name), img)
        names[title] = name
    return names
