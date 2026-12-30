#!/usr/bin/env python3
"""
mnist_cv_pipeline.py - Full OpenCV Image Preprocessing Pipeline for Kria KV260 MNIST Accelerator
Performs:
1. Adaptive Gaussian Thresholding (handles non-uniform illumination and paper shadows)
2. Contour Extraction & Filtering (isolates handwritten digit from desk/paper boundaries)
3. Bounding-Box Aspect Ratio Preservation (fits within 20x20 inner bounding box)
4. Center-of-Mass Centroid Shifting (aligns digit center of mass to (13.5, 13.5))
5. INT8 Quantization & Flattening (scales to signed 8-bit [0, 127] for hardware BRAM streaming)
"""

import cv2
import numpy as np
from PIL import Image

def preprocess_mnist_cv(image_input):
    """
    Full OpenCV preprocessing pipeline.
    Accepts: file path, PIL Image, or numpy array.
    Returns:
        prep_img: 28x28 PIL Image
        quantized_int8: np.int8 array of shape (784,) scaled [0, 127]
        metadata: dict with bounding box, centroid, and area metrics
    """
    if isinstance(image_input, str):
        rgb = cv2.imread(image_input)
        if rgb is None:
            raise FileNotFoundError(f"Cannot read image: {image_input}")
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    elif isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert('RGB'))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 3:
            rgb = image_input
            gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_input
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        raise TypeError("Unsupported image input type")

    h, w = gray.shape

    # Differentiate between black-canvas (white digit) vs photo on white paper
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_mean = np.mean(border)
    bright_ratio = np.sum(gray > 80) / float(gray.size)

    if border_mean < 45 and bright_ratio < 0.25:
        # Dark canvas / standard MNIST style
        binary_stroke = np.where(gray > 30, gray, 0).astype(np.uint8)
    else:
        # Step 1: Paper detection & desk shadow isolation
        paper_thresh = (gray > 80).astype(np.uint8) * 255
        cnts_p, _ = cv2.findContours(paper_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        paper_mask = np.zeros_like(gray)
        if cnts_p:
            for c in cnts_p:
                if cv2.contourArea(c) > 400:
                    cv2.drawContours(paper_mask, [c], -1, 255, -1)
        else:
            paper_mask = np.ones_like(gray) * 255

        erode_size = max(5, int(min(h, w) * 0.03))
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (erode_size, erode_size))
        safe_paper = cv2.erode(paper_mask, kernel_erode)
        if np.sum(safe_paper) == 0:
            safe_paper = paper_mask

        # Step 2: Adaptive Gaussian Thresholding
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        block_size = max(15, (min(h, w) // 20) * 2 + 1)
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, block_size, 12)

        # Detect colored ink (blue/black ballpoint pens)
        b = rgb[:, :, 0].astype(int)
        r = rgb[:, :, 2].astype(int)
        colored_ink = (b - r > 15) | (r - b > 20)

        ink_only = cv2.bitwise_and(th, safe_paper)
        ink_only = np.where((safe_paper > 0) & colored_ink, 255, ink_only).astype(np.uint8)

        # Morphological noise cleanup
        kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary_stroke = cv2.morphologyEx(ink_only, cv2.MORPH_OPEN, kernel_clean)
        binary_stroke = cv2.morphologyEx(binary_stroke, cv2.MORPH_CLOSE, kernel_clean)

    # Step 3: Contour Extraction & Bounding-Box Aspect Ratio Preservation
    coords = np.argwhere(binary_stroke > 40)
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        cropped = binary_stroke[y0:y1, x0:x1]
        ch, cw = cropped.shape

        # Scale digit to fit in 20x20 box preserving aspect ratio
        if cw > ch:
            nw = 20
            nh = max(1, int(round(ch * 20.0 / cw)))
        else:
            nh = 20
            nw = max(1, int(round(cw * 20.0 / ch)))

        resized = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA)

        # Place onto 28x28 canvas
        canvas = np.zeros((28, 28), dtype=np.uint8)
        top = (28 - nh) // 2
        left = (28 - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized

        # Step 4: Center-of-Mass Centroid Shifting
        tot = np.sum(canvas)
        if tot > 0:
            cy = np.sum(canvas * np.arange(28)[:, None]) / tot
            cx = np.sum(canvas * np.arange(28)[None, :]) / tot
            sy = int(round(13.5 - cy))
            sx = int(round(13.5 - cx))
            canvas = np.roll(canvas, sy, axis=0)
            canvas = np.roll(canvas, sx, axis=1)
            # Clip rolled wrap-around borders
            if sy > 0: canvas[:sy, :] = 0
            elif sy < 0: canvas[sy:, :] = 0
            if sx > 0: canvas[:, :sx] = 0
            elif sx < 0: canvas[:, sx:] = 0

        res_float = canvas.astype(np.float32)
        meta = {"bbox": (x0, y0, x1 - x0, y1 - y0), "nh": nh, "nw": nw, "cx": cx, "cy": cy}
    else:
        res_float = cv2.resize(gray, (28, 28)).astype(np.float32)
        meta = {"bbox": (0, 0, w, h), "nh": 28, "nw": 28, "cx": 13.5, "cy": 13.5}

    # Step 5: INT8 Quantization (scale to signed [0, 127] for hardware)
    scaled_int8 = np.clip(np.round(res_float / 255.0 * 127.0), 0, 127).astype(np.int8)
    prep_img = Image.fromarray(np.clip(res_float, 0, 255).astype(np.uint8))

    return prep_img, scaled_int8.flatten(), meta

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        img_out, q_pix, m = preprocess_mnist_cv(sys.argv[1])
        print(f"Preprocessed {sys.argv[1]}: 784 pixels, min={q_pix.min()}, max={q_pix.max()}, meta={m}")
    else:
        print("mnist_cv_pipeline.py ready.")
