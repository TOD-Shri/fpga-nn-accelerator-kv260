#!/usr/bin/env python3
"""
image_to_mem.py
Converts any PNG / JPG / JPEG image of a handwritten digit into a 784-line .mem file
ready for Kria FPGA accelerator hardware inference.
"""

import sys
import os
import numpy as np
try:
    from PIL import Image, ImageOps
except ImportError:
    print("Installing Pillow...")
    os.system("pip install pillow")
    from PIL import Image, ImageOps

def convert_image_to_mem(image_path, output_mem_path=None):
    if not os.path.exists(image_path):
        print(f"Error: File not found: {image_path}")
        return None

    if output_mem_path is None:
        base = os.path.splitext(image_path)[0]
        output_mem_path = f"{base}.mem"

    # 1. Open image and convert to grayscale
    img = Image.open(image_path).convert('L')

    # 2. Check if background is white (common for photos of paper), invert so digit is bright on dark
    arr = np.array(img)
    # If the corners/borders are mostly bright (>128), it is dark ink on white paper -> invert it
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.mean(border_pixels) > 127:
        img = ImageOps.invert(img)

    # 3. Resize to 28x28 (standard MNIST input dimension) using antialiasing
    img_28 = img.resize((28, 28), Image.Resampling.LANCZOS)
    arr_28 = np.array(img_28, dtype=np.float32)

    # 4. Scale from [0..255] to [0..127] (signed 8-bit positive range for RTL accelerator)
    arr_scaled = np.clip(np.round(arr_28 / 255.0 * 127.0), 0, 127).astype(np.int8)

    # 5. Write to .mem file (784 lines, 2-digit hex)
    flat_pixels = arr_scaled.flatten()
    with open(output_mem_path, "w") as f:
        for val in flat_pixels:
            f.write(f"{int(val) & 0xFF:02X}\n")

    print("==========================================")
    print(f"✅ Successfully converted: {image_path}")
    print(f"📁 Saved hardware .mem file: {output_mem_path}")
    print("==========================================")

    # 6. Render preview in terminal
    chars = " .:-=+*#%@"
    print("\n--- 28x28 Terminal ASCII Preview ---")
    for r in range(28):
        row_str = ""
        for c in range(28):
            v = arr_scaled[r, c]
            idx = int(v / 127.0 * (len(chars) - 1))
            row_str += chars[idx] * 2
        print(row_str)
    print("------------------------------------\n")

    return output_mem_path

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 image_to_mem.py <my_digit.png/jpg> [output.mem]")
        print("Example: python3 image_to_mem.py digit7.png")
        sys.exit(1)

    img_file = sys.argv[1]
    out_file = sys.argv[2] if len(sys.argv) > 2 else None
    convert_image_to_mem(img_file, out_file)
