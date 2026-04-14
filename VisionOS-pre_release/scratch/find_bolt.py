import cv2
import numpy as np
import os

img_path = "/home/meghapranay/visionsystem/VisionOS-pre_release/VisionOS-pre_release/testcases/Pic_2026_03_31_134417_1.bmp"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    print(f"Error: Could not load {img_path}")
    exit(1)

_, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if not contours:
    print("No contours found.")
    exit(1)

c = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(c)
print(f"BOLT BOUNDING BOX (5K): x={x}, y={y}, w={w}, h={h}")

vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 10)
cv2.imwrite("bolt_bbox.png", vis)
