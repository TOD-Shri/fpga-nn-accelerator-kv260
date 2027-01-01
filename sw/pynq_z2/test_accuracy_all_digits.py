#!/usr/bin/env python3
"""
test_accuracy_all_digits.py
Verification test suite for PYNQ-Z2 MNIST hardware accelerator across all 10 digits.
"""

import os
import glob
import time
from pynq_mnist_overlay import PYNQMNISTOverlay

def load_mem_file(mem_path):
    pixels = []
    with open(mem_path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                pixels.append(int(line, 16))
    return pixels

def main():
    print("================================================================")
    print("🧪 PYNQ-Z2 MNIST HARDWARE ACCELERATOR - MULTI-DIGIT VERIFICATION")
    print("================================================================")
    
    accel = PYNQMNISTOverlay()
    mem_files = sorted(glob.glob("test_pixels_digit*.mem"))
    if not mem_files:
        mem_files = sorted(glob.glob("../test_pixels_digit*.mem"))

    if not mem_files:
        print("Error: No test_pixels_digit*.mem files found!")
        return

    correct = 0
    total = len(mem_files)

    for mf in mem_files:
        basename = os.path.basename(mf)
        # Parse expected digit from filename: test_pixels_digit<D>.mem
        expected_str = basename.replace("test_pixels_digit", "").replace(".mem", "")
        if not expected_str.isdigit():
            continue
        expected = int(expected_str)

        pixels = load_mem_file(mf)
        pred, lat, done, writes = accel.run_inference(pixels)

        status = "✅ PASS" if pred == expected else "❌ FAIL"
        if pred == expected:
            correct += 1

        print(f"[{status}] File: {basename:<22} | Expected: {expected} | Predicted: {pred} | Latency: {lat:.2f} ms | DONE: {done}")

    accuracy = (correct / total) * 100.0 if total > 0 else 0.0
    print("----------------------------------------------------------------")
    print(f"Overall Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    print("================================================================")

if __name__ == "__main__":
    main()
