#!/usr/bin/env python3
"""
test_accuracy_all_digits.py
Tests the Kria KV260 hardware accelerator across all 10 digits (0 to 9)
and reports individual prediction scores, latency, and overall accuracy.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Expects images/d0.png .. images/d9.png relative to working directory

from kria_mnist_overlay import KriaMNISTOverlay

print("=" * 65)
print("🧠 TESTING KRIA KV260 ACCELERATOR ON ALL 10 DIGITS (0 to 9)")
print("=" * 65)

accel = KriaMNISTOverlay()

correct = 0
total = 10
latencies = []

for d in range(10):
    img_path = f"images/d{d}.png"
    if not os.path.exists(img_path):
        print(f"❌ Missing {img_path}")
        continue
    pred, lat, _, _ = accel.predict(img_path)
    latencies.append(lat)
    status = "✅ PASS" if pred == d else "❌ FAIL"
    if pred == d:
        correct += 1
    print(f"{status} | True Digit: {d} -> FPGA Hardware Predicted: {pred} | Latency: {lat:.2f} ms")

accel.close()

avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
acc = (correct / total) * 100.0

print("=" * 65)
print(f"📊 SUMMARY: {correct}/{total} Correct ({acc:.1f}% Accuracy)")
print(f"⚡ Average Hardware Latency: {avg_lat:.2f} ms per digit")
print("=" * 65)
