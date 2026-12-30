#!/usr/bin/env python3
"""
train_anpr_alphanumeric.py
Two-Phase Training for 36-Class Alphanumeric Vehicle License Plate Recognition:
Phase 1: Quantization-Aware Training (QAT) with exact physical RTL integer arithmetic
         (shift >>> 9 for Layer 0, >>> 8 for Layer 1).
Phase 2: Validation on both isolated character glyphs and full license plate images.
Phase 3: Export bit-exact model_weights_anpr36.npz and Vivado BRAM .coe files.
"""

import os
import sys
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from dataset.synthetic_plate_generator import generate_char_image, generate_full_plate_image, CLASS_LIST
from segmentation.plate_segmenter import PlateSegmenter

# Set seeds
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

def ste_round(x):
    return x + (torch.round(x) - x).detach()

def ste_clamp(x, min_v, max_v):
    return x + (torch.clamp(x, min_v, max_v) - x).detach()

def ste_floor(x):
    return x + (torch.floor(x) - x).detach()

class ANPR_HardwareNet(nn.Module):
    def __init__(self):
        super(ANPR_HardwareNet, self).__init__()
        self.fc0 = nn.Linear(784, 128)
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 36)

        # Scale factors to quantize floating weights to INT8 range [-128, 127]
        self.s0 = 512.0
        self.s1 = 256.0
        self.s2 = 128.0

    def forward(self, x):
        """
        Bit-exact hardware arithmetic:
        x: (batch, 784) in integer range [0, 127]
        """
        w0_q = ste_clamp(ste_round(self.fc0.weight * self.s0), -128.0, 127.0)
        b0_q = ste_round(self.fc0.bias * (self.s0 * 127.0))

        w1_q = ste_clamp(ste_round(self.fc1.weight * self.s1), -128.0, 127.0)
        b1_q = ste_round(self.fc1.bias * (self.s1 * 127.0))

        w2_q = ste_clamp(ste_round(self.fc2.weight * self.s2), -128.0, 127.0)
        b2_q = ste_round(self.fc2.bias * (self.s2 * 127.0))

        # Layer 0 MAC: dot + bias -> ReLU -> shift >>> 9 -> clamp [0, 127]
        y0 = torch.matmul(x, w0_q.t()) + b0_q
        a0 = ste_clamp(ste_floor(torch.relu(y0) / 512.0), 0.0, 127.0)

        # Layer 1 MAC: dot + bias -> ReLU -> shift >>> 8 -> clamp [0, 127]
        y1 = torch.matmul(a0, w1_q.t()) + b1_q
        a1 = ste_clamp(ste_floor(torch.relu(y1) / 256.0), 0.0, 127.0)

        # Layer 2 MAC: dot + bias
        y2 = torch.matmul(a1, w2_q.t()) + b2_q

        # Scaled logits for CrossEntropy stability
        return y2 / 256.0

    def export_quantized_weights(self):
        """Exports physical INT8 weights and INT32 biases."""
        with torch.no_grad():
            w0 = np.clip(np.round(self.fc0.weight.cpu().numpy() * self.s0), -128, 127).astype(np.int8)
            b0 = np.round(self.fc0.bias.cpu().numpy() * self.s0 * 127.0).astype(np.int32)

            w1 = np.clip(np.round(self.fc1.weight.cpu().numpy() * self.s1), -128, 127).astype(np.int8)
            b1 = np.round(self.fc1.bias.cpu().numpy() * self.s1 * 127.0).astype(np.int32)

            w2 = np.clip(np.round(self.fc2.weight.cpu().numpy() * self.s2), -128, 127).astype(np.int8)
            b2 = np.round(self.fc2.bias.cpu().numpy() * self.s2 * 127.0).astype(np.int32)

            return {
                "w0": w0, "b0": b0,
                "w1": w1, "b1": b1,
                "w2": w2, "b2": b2
            }

def write_coe_weights(filename, matrix):
    """Exports 2D weight matrix to Xilinx BRAM .coe file (HEX)."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        f.write("memory_initialization_radix=16;\n")
        f.write("memory_initialization_vector=\n")
        flat = matrix.flatten()
        for i, val in enumerate(flat):
            uval = int(val) & 0xFF
            end_char = ";" if i == len(flat) - 1 else ","
            f.write(f"{uval:02X}{end_char}\n")

def write_coe_biases(filename, vector):
    """Exports 1D bias vector to Xilinx BRAM .coe file (32-bit HEX)."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        f.write("memory_initialization_radix=16;\n")
        f.write("memory_initialization_vector=\n")
        for i, val in enumerate(vector):
            uval = int(val) & 0xFFFFFFFF
            end_char = ";" if i == len(vector) - 1 else ","
            f.write(f"{uval:08X}{end_char}\n")

def run_training():
    print("=" * 68)
    print("🚀 TRAINING 36-CLASS ALPHANUMERIC MODEL FOR KRIA KV260 ALPR")
    print("=" * 68)

    print("Generating comprehensive alphanumeric glyph dataset (36 classes)...")
    X_train, y_train = [], []
    X_val, y_val = [], []

    for cls_idx, ch in enumerate(CLASS_LIST):
        # 1000 training samples per class = 36,000 total
        for _ in range(1000):
            img = generate_char_image(ch)
            X_train.append((img.reshape(-1) >> 1).astype(np.float32))
            y_train.append(cls_idx)
        # 150 validation samples per class = 5,400 total
        for _ in range(150):
            img = generate_char_image(ch)
            X_val.append(img)
            y_val.append(cls_idx)

    X_train = torch.tensor(np.array(X_train), dtype=torch.float32)
    y_train = torch.tensor(np.array(y_train), dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)

    model = ANPR_HardwareNet()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Training Hardware-Exact Quantization-Aware Model (20 Epochs) ---")
    for epoch in range(1, 21):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        t0 = time.time()
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += len(y)

        scheduler.step()
        train_acc = correct / total * 100.0
        print(f"Epoch {epoch:02d}/15 | Loss: {total_loss/total:.4f} | Train Acc: {train_acc:.2f}% | Time: {time.time()-t0:.1f}s")

    # Export Weights
    print("\n--- Exporting Bit-Exact Weights for Kria Hardware & Software Engines ---")
    q_weights = model.export_quantized_weights()
    w0, b0 = q_weights["w0"], q_weights["b0"]
    w1, b1 = q_weights["w1"], q_weights["b1"]
    w2, b2 = q_weights["w2"], q_weights["b2"]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    npz_path = os.path.join(base_dir, "model_weights_anpr36.npz")
    np.savez_compressed(npz_path, **q_weights)
    print(f"✅ Saved NumPy weights to: {npz_path}")

    coe_dir = os.path.join(base_dir, "coe_anpr")
    write_coe_weights(os.path.join(coe_dir, "layer0_weights_anpr.coe"), w0)
    write_coe_biases(os.path.join(coe_dir, "layer0_biases_anpr.coe"), b0)
    write_coe_weights(os.path.join(coe_dir, "layer1_weights_anpr.coe"), w1)
    write_coe_biases(os.path.join(coe_dir, "layer1_biases_anpr.coe"), b1)
    write_coe_weights(os.path.join(coe_dir, "layer2_weights_anpr.coe"), w2)
    write_coe_biases(os.path.join(coe_dir, "layer2_biases_anpr.coe"), b2)
    print(f"✅ Saved Vivado .coe BRAM files to: {coe_dir}/")

    # Evaluate bit-exact integer inference on validation set
    from model.anpr_model import FastANPRInferenceEngine
    engine = FastANPRInferenceEngine(q_weights)

    val_correct = 0
    for img, lbl in zip(X_val, y_val):
        ch, conf, idx = engine.predict_char(img)
        if idx == lbl:
            val_correct += 1

    val_acc = val_correct / len(y_val) * 100.0
    print("=" * 68)
    print(f"🎯 VALIDATION ACCURACY (36 CLASSES): {val_acc:.2f}% ({val_correct}/{len(y_val)})")
    print("=" * 68)

    # Evaluate End-to-End on Full Vehicle License Plates
    segmenter = PlateSegmenter()
    test_plates = [
        "MH12DE1433", "DL4CAF5032", "KA01AB9876", "HR26DK8392",
        "GJ01XY2468", "WB06H1984", "TN09BK4512", "UP32AB7788"
    ]
    print("\n--- END-TO-END VEHICLE LICENSE PLATE RECOGNITION BENCHMARK ---")
    plate_matches = 0
    total_chars_tested = 0
    total_chars_correct = 0

    for tp in test_plates:
        plate_bgr, _, _ = generate_full_plate_image(tp, bg_type=random.choice(["white", "yellow"]))
        chars, _, vis = segmenter.segment_characters(plate_bgr)
        recog_str, avg_conf = engine.predict_plate_string(chars)

        # Count character matches
        for c_gt, c_pred in zip(tp, recog_str):
            if c_gt == c_pred:
                total_chars_correct += 1
        total_chars_tested += len(tp)

        is_match = (recog_str == tp)
        if is_match:
            plate_matches += 1
        tag = "✅ MATCH" if is_match else "❌ MISMATCH"
        print(f"{tag:10s} | Target: {tp:10s} | Detected: {recog_str:10s} | Avg Conf: {avg_conf*100:5.1f}% | ({len(chars)}/{len(tp)} chars)")

    print("-" * 68)
    print(f"License Plate Exact Match Rate: {plate_matches}/{len(test_plates)} ({plate_matches/len(test_plates)*100:.1f}%)")
    print(f"Character Recognition Accuracy: {total_chars_correct}/{total_chars_tested} ({total_chars_correct/total_chars_tested*100:.2f}%)")
    print("=" * 68)

if __name__ == "__main__":
    run_training()
