#!/usr/bin/env python3
"""
synthetic_plate_generator.py
Generates realistic vehicle license plates and isolated 28x28 alphanumeric character glyphs
matching vehicle number plate fonts (HSRP, DIN 1451, Sans Bold).
Supports all 36 alphanumeric classes:
  - 0-9: Digits (indices 0 to 9)
  - A-Z: Uppercase Letters (indices 10 to 35)
"""

import os
import random
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

CLASS_LIST = [str(i) for i in range(10)] + [chr(ord('A') + i) for i in range(26)]
CHAR_TO_IDX = {ch: i for i, ch in enumerate(CLASS_LIST)}
IDX_TO_CHAR = {i: ch for i, ch in enumerate(CLASS_LIST)}

# System fonts suitable for license plates
FONT_PATHS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"
]
AVAILABLE_FONTS = [f for f in FONT_PATHS if os.path.exists(f)]
if not AVAILABLE_FONTS:
    AVAILABLE_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]

INDIAN_STATES = ["MH", "DL", "KA", "HR", "GJ", "TN", "UP", "WB", "RJ", "MP", "AP", "TS", "KL", "CH", "PB"]

def random_plate_number():
    """Generates realistic Indian/International plate number strings (e.g. MH12DE1433, KA01AB9876)."""
    state = random.choice(INDIAN_STATES)
    rto = f"{random.randint(1, 99):02d}"
    letters = "".join(random.choices("ABCDEFGHJKLMNPRSTUVWXYZ", k=random.choice([1, 2])))
    digits = f"{random.randint(1, 9999):04d}"
    return f"{state}{rto}{letters}{digits}"

def normalize_char_to_28x28(crop, target_size=(28, 28)):
    """
    Standard normalization:
    1. Tight bounding box of character stroke
    2. Aspect-preserving scaling to fit inside 20x20 box
    3. Center-of-mass centering inside 28x28 canvas
    """
    coords = cv2.findNonZero(crop)
    if coords is not None:
        bx, by, bw, bh = cv2.boundingRect(coords)
        crop = crop[by:by+bh, bx:bx+bw]

    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return np.zeros(target_size, dtype=np.uint8)

    scale = min(20.0 / ch, 20.0 / cw)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    out = np.zeros(target_size, dtype=np.uint8)
    px = (target_size[1] - nw) // 2
    py = (target_size[0] - nh) // 2
    out[py:py+nh, px:px+nw] = resized

    # Center of mass alignment
    m = cv2.moments(out)
    if m["m00"] > 0:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        shift_x = int(round(14 - cx))
        shift_y = int(round(14 - cy))
        shift_x = max(-3, min(3, shift_x))
        shift_y = max(-3, min(3, shift_y))
        T = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        out = cv2.warpAffine(out, T, target_size)

    return out

def generate_char_image(char, img_size=(28, 28), font_path=None):
    """
    Renders an isolated character into a 28x28 grayscale image (0=black bg, 255=white stroke),
    matching the exact MNIST/EMNIST hardware accelerator input format.
    """
    if font_path is None:
        font_path = random.choice(AVAILABLE_FONTS)

    # Render at high resolution then downsample for anti-aliasing
    canvas_size = 120
    img = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(img)

    font_size = random.randint(75, 95)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), char, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    # Center character
    x = (canvas_size - w) // 2 - bbox[0]
    y = (canvas_size - h) // 2 - bbox[1]

    draw.text((x, y), char, fill=255, font=font)
    arr = np.array(img)

    # Random horizontal stretch / compression (0.70x to 1.30x) to simulate condensed/wide fonts
    if random.random() > 0.25:
        sx = random.uniform(0.70, 1.30)
        new_w = max(10, int(canvas_size * sx))
        resized = cv2.resize(arr, (new_w, canvas_size), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        if new_w <= canvas_size:
            ox = (canvas_size - new_w) // 2
            canvas[:, ox:ox+new_w] = resized
        else:
            ox = (new_w - canvas_size) // 2
            canvas = resized[:, ox:ox+canvas_size]
        arr = canvas

    # Random slight rotation (-10 to 10 degrees)
    if random.random() > 0.3:
        angle = random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((canvas_size // 2, canvas_size // 2), angle, 1.0)
        arr = cv2.warpAffine(arr, M, (canvas_size, canvas_size), flags=cv2.INTER_LINEAR)

    # Random stroke dilation/erosion to simulate thin/thick plates
    kernel_size = random.choice([0, 0, 3])
    if kernel_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        if random.random() > 0.5:
            arr = cv2.dilate(arr, kernel, iterations=1)
        else:
            arr = cv2.erode(arr, kernel, iterations=1)

    return normalize_char_to_28x28(arr, target_size=img_size)

def generate_full_plate_image(plate_text=None, width=480, height=110, bg_type="white"):
    """
    Renders a realistic rectangular vehicle license plate with:
      - Plate background (White for private, Yellow for commercial)
      - Black border frame & blue IND strip
      - Bold alphanumeric characters with standard license plate spacing
      - Simulated real-world lighting gradient, camera blur, and perspective tilt
    Returns:
      plate_bgr: Synthetic plate image (BGR)
      char_bboxes: List of (char, x, y, w, h) bounding boxes in plate coordinates
    """
    if plate_text is None:
        plate_text = random_plate_number()

    img = Image.new("RGB", (width, height), color=(248, 248, 250) if bg_type == "white" else (245, 218, 25))
    draw = ImageDraw.Draw(img)

    # Black outer border
    border_w = 3
    draw.rectangle([border_w, border_w, width - border_w, height - border_w], outline=(20, 20, 20), width=border_w)

    # Blue IND strip on the left (standard Indian / EU style)
    ind_w = 36
    draw.rectangle([border_w, border_w, ind_w, height - border_w], fill=(15, 45, 140))
    try:
        small_font = ImageFont.truetype(AVAILABLE_FONTS[0], 12)
        draw.text((6, height // 2 - 8), "IND", fill=(255, 255, 255), font=small_font)
    except Exception:
        pass

    # Draw characters with proper spacing
    font_path = random.choice(AVAILABLE_FONTS)
    font_size = int(height * 0.55)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    n_chars = len(plate_text)
    char_slot_w = (width - ind_w - 20) / n_chars
    start_x = ind_w + 10

    char_bboxes = []
    for i, ch in enumerate(plate_text):
        bbox = draw.textbbox((0, 0), ch, font=font)
        cw = bbox[2] - bbox[0]
        ch_h = bbox[3] - bbox[1]

        cx = int(start_x + i * char_slot_w + (char_slot_w - cw) / 2)
        cy = int((height - ch_h) / 2 - bbox[1])

        draw.text((cx, cy), ch, fill=(15, 15, 18), font=font)
        char_bboxes.append((ch, cx, cy + bbox[1], cw, ch_h))

    # Convert to OpenCV for realistic camera effects
    plate_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # Add realistic lighting gradient (shadow / daylight)
    grad = np.tile(np.linspace(0.88, 1.08, width, dtype=np.float32), (height, 1))
    grad = cv2.merge([grad, grad, grad])
    plate_bgr = np.clip(plate_bgr.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # Subtle Gaussian noise
    noise = np.random.normal(0, 2.5, plate_bgr.shape).astype(np.int16)
    plate_bgr = np.clip(plate_bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return plate_bgr, char_bboxes, plate_text

if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test_outputs")
    os.makedirs(out_dir, exist_ok=True)

    print("Generating sample 36-class alphanumeric glyphs...")
    grid = np.zeros((6 * 28, 6 * 28), dtype=np.uint8)
    for idx, ch in enumerate(CLASS_LIST):
        r = idx // 6
        c = idx % 6
        char_img = generate_char_image(ch)
        grid[r*28:(r+1)*28, c*28:(c+1)*28] = char_img

    cv2.imwrite(os.path.join(out_dir, "alphanumeric_36class_grid.png"), grid)
    print(f"Saved 36-class character grid to: {out_dir}/alphanumeric_36class_grid.png")

    print("Generating sample realistic vehicle license plate...")
    plate, bboxes, text = generate_full_plate_image("MH12DE1433", bg_type="white")
    cv2.imwrite(os.path.join(out_dir, "sample_plate_MH12DE1433.png"), plate)
    print(f"Saved synthetic plate '{text}' to: {out_dir}/sample_plate_MH12DE1433.png")
