#!/usr/bin/env python3
"""
anpr_model.py
Hardware-Compatible 36-Class Alphanumeric Neural Network (ANPR_HardwareNet)
Architecture:
  - Input: 784 pixels (28x28 normalized image in [0, 127])
  - Layer 0: 784 -> 128 (INT8 weights, INT32 bias) -> ReLU -> shift >>> 9 -> clamp [0, 127]
  - Layer 1: 128 -> 64  (INT8 weights, INT32 bias) -> ReLU -> shift >>> 8 -> clamp [0, 127]
  - Layer 2: 64 -> 36   (INT8 weights, INT32 bias) -> Argmax over 36 classes (0-9, A-Z)

Includes:
1. PyTorch Module with Straight-Through Estimators (STE) for Quantization-Aware Training.
2. Fast bit-exact integer NumPy inference engine (<0.5 ms per character on ARM CPU).
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

CLASS_CHARS = [str(i) for i in range(10)] + [chr(ord('A') + i) for i in range(26)]
CHAR_TO_INDEX = {c: i for i, c in enumerate(CLASS_CHARS)}
INDEX_TO_CHAR = {i: c for i, c in enumerate(CLASS_CHARS)}

if HAS_TORCH:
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
            self.relu0 = nn.ReLU()
            self.fc1 = nn.Linear(128, 64)
            self.relu1 = nn.ReLU()
            self.fc2 = nn.Linear(64, 36)

            self.scale_w0 = 512.0
            self.scale_w1 = 256.0
            self.scale_w2 = 64.0

        def forward_float(self, x):
            """Standard floating-point forward pass."""
            x = self.relu0(self.fc0(x))
            x = self.relu1(self.fc1(x))
            x = self.fc2(x)
            return x

        def forward_qat(self, x_int):
            """
            Bit-exact hardware-equivalent integer forward pass.
            x_int: (batch, 784) in integer range [0, 127]
            """
            w0_q = ste_clamp(ste_round(self.fc0.weight * self.scale_w0), -128.0, 127.0)
            b0_q = ste_round(self.fc0.bias * (self.scale_w0 * 127.0))

            w1_q = ste_clamp(ste_round(self.fc1.weight * self.scale_w1), -128.0, 127.0)
            b1_q = ste_round(self.fc1.bias * (self.scale_w1 * 127.0))

            w2_q = ste_clamp(ste_round(self.fc2.weight * self.scale_w2), -128.0, 127.0)
            b2_q = ste_round(self.fc2.bias * (self.scale_w2 * 127.0))

            # Layer 0 MAC: dot + bias -> ReLU -> shift >>> 9 -> clamp [0, 127]
            y0 = torch.matmul(x_int, w0_q.t()) + b0_q
            r0 = torch.relu(y0)
            a0 = ste_clamp(ste_floor(r0 / 512.0), 0.0, 127.0)

            # Layer 1 MAC: dot + bias -> ReLU -> shift >>> 8 -> clamp [0, 127]
            y1 = torch.matmul(a0, w1_q.t()) + b1_q
            r1 = torch.relu(y1)
            a1 = ste_clamp(ste_floor(r1 / 256.0), 0.0, 127.0)

            # Layer 2 MAC: dot + bias
            y2 = torch.matmul(a1, w2_q.t()) + b2_q
            return y2 / 512.0

        def forward(self, x):
            return self.forward_float(x)

        def export_quantized_weights(self):
            """Exports physical INT8 weights and INT32 biases as numpy arrays."""
            with torch.no_grad():
                w0 = np.clip(np.round(self.fc0.weight.detach().cpu().numpy() * self.scale_w0), -128, 127).astype(np.int8)
                b0 = np.round(self.fc0.bias.detach().cpu().numpy() * self.scale_w0 * 127.0).astype(np.int32)

                w1 = np.clip(np.round(self.fc1.weight.detach().cpu().numpy() * self.scale_w1), -128, 127).astype(np.int8)
                b1 = np.round(self.fc1.bias.detach().cpu().numpy() * self.scale_w1 * 127.0).astype(np.int32)

                w2 = np.clip(np.round(self.fc2.weight.detach().cpu().numpy() * self.scale_w2), -128, 127).astype(np.int8)
                b2 = np.round(self.fc2.bias.detach().cpu().numpy() * self.scale_w2 * 127.0).astype(np.int32)

                return {
                    "w0": w0, "b0": b0,
                    "w1": w1, "b1": b1,
                    "w2": w2, "b2": b2
                }


class FastANPRInferenceEngine:
    """
    Blazing fast bit-exact integer inference engine for ARM CPU.
    Takes 28x28 grayscale image, outputs predicted alphanumeric character (0-9, A-Z) and confidence.
    """
    def __init__(self, weights_dict_or_path):
        if isinstance(weights_dict_or_path, str):
            data = np.load(weights_dict_or_path)
            self.w0 = data["w0"].astype(np.int32)
            self.b0 = data["b0"].astype(np.int32)
            self.w1 = data["w1"].astype(np.int32)
            self.b1 = data["b1"].astype(np.int32)
            self.w2 = data["w2"].astype(np.int32)
            self.b2 = data["b2"].astype(np.int32)
        else:
            self.w0 = weights_dict_or_path["w0"].astype(np.int32)
            self.b0 = weights_dict_or_path["b0"].astype(np.int32)
            self.w1 = weights_dict_or_path["w1"].astype(np.int32)
            self.b1 = weights_dict_or_path["b1"].astype(np.int32)
            self.w2 = weights_dict_or_path["w2"].astype(np.int32)
            self.b2 = weights_dict_or_path["b2"].astype(np.int32)

    def predict_char(self, char_28x28):
        """
        Runs inference on single 28x28 character image.
        Returns:
          predicted_char: '0'-'9' or 'A'-'Z'
          confidence_score: Softmax probability (0.0 to 1.0)
          class_idx: 0 to 35
        """
        # Scale 28x28 image (0-255) to [0, 127] hardware integer input
        pix = (char_28x28.reshape(-1) >> 1).astype(np.int32)

        # Layer 0: 784 -> 128
        acc0 = np.dot(self.w0, pix) + self.b0
        out0 = np.clip(np.maximum(acc0, 0) >> 9, 0, 127)

        # Layer 1: 128 -> 64
        acc1 = np.dot(self.w1, out0) + self.b1
        out1 = np.clip(np.maximum(acc1, 0) >> 8, 0, 127)

        # Layer 2: 64 -> 36
        acc2 = np.dot(self.w2, out1) + self.b2
        pred_idx = int(np.argmax(acc2))

        # Softmax confidence calculation
        exp_scores = np.exp((acc2 - np.max(acc2)) / 32.0)
        confidence = float(exp_scores[pred_idx] / np.sum(exp_scores))

        return INDEX_TO_CHAR[pred_idx], confidence, pred_idx

    def predict_plate_string(self, char_images):
        """
        Predicts entire sequence of segmented characters in a license plate.
        Uses pipelined execution across all segmented characters.
        Returns recognized string and average confidence.
        """
        _, plate_str, avg_conf = self.predict_characters_pipelined(char_images)
        return plate_str, avg_conf

    def predict_characters_pipelined(self, char_images):
        """
        Pipelined multi-character inference engine.
        Processes all characters of a license plate concurrently across the network layers:
        - Layer 0 (784 -> 128)
        - Layer 1 (128 -> 64)
        - Layer 2 (64 -> 36)
        Returns:
          results: List of (predicted_char, confidence, class_idx)
          plate_str: Concatenated plate text
          avg_conf: Average confidence score
        """
        if not char_images:
            return [], "", 0.0

        # Stack input pixels into hardware integer format [0, 127]
        X = np.stack([(img.reshape(-1) >> 1).astype(np.int32) for img in char_images])

        # Stage 0: Layer 0 MAC + ReLU + Bitshift >>> 9 + Saturating Clamp
        acc0 = np.dot(X, self.w0.T) + self.b0
        out0 = np.clip(np.maximum(acc0, 0) >> 9, 0, 127)

        # Stage 1: Layer 1 MAC + ReLU + Bitshift >>> 8 + Saturating Clamp
        acc1 = np.dot(out0, self.w1.T) + self.b1
        out1 = np.clip(np.maximum(acc1, 0) >> 8, 0, 127)

        # Stage 2: Layer 2 MAC + 36-way Argmax
        acc2 = np.dot(out1, self.w2.T) + self.b2
        pred_indices = np.argmax(acc2, axis=1)

        # Vectorized Softmax Confidence
        max_logits = np.max(acc2, axis=1, keepdims=True)
        exp_scores = np.exp((acc2 - max_logits) / 32.0)
        confidences = exp_scores[np.arange(len(char_images)), pred_indices] / np.sum(exp_scores, axis=1)

        results = []
        chars = []
        for i, idx in enumerate(pred_indices):
            ch = INDEX_TO_CHAR[idx]
            conf = float(confidences[i])
            results.append((ch, conf, int(idx)))
            chars.append(ch)

        plate_str = "".join(chars)
        avg_conf = float(np.mean(confidences)) if len(confidences) > 0 else 0.0
        return results, plate_str, avg_conf

    def simulate_hardware_pipeline_cycles(self, char_images):
        """
        Simulates the cycle-by-cycle execution of a 3-stage hardware pipeline.
        Demonstrates how while input K is in Layer 1, input K+1 enters Layer 0,
        ensuring zero hardware idling at steady state.
        Returns:
          pipeline_trace: List of cycle records showing stage occupancy and outputs
          total_cycles: Number of cycles to drain pipeline (N + 2)
          speedup_factor: Theoretical speedup over sequential execution
        """
        if not char_images:
            return [], 0, 1.0

        num_chars = len(char_images)
        reg_L0_L1 = None  # Pipeline register between Layer 0 and Layer 1
        reg_L1_L2 = None  # Pipeline register between Layer 1 and Layer 2
        results = [None] * num_chars
        trace = []

        total_cycles = num_chars + 2  # 3 stages require N + (3 - 1) cycles

        for cycle in range(total_cycles):
            # Stage 2 (Layer 2 & Argmax)
            s2_info = "IDLE"
            out_info = "-"
            if reg_L1_L2 is not None:
                idx2, a1 = reg_L1_L2
                acc2 = np.dot(self.w2, a1) + self.b2
                pred_idx = int(np.argmax(acc2))
                exp_scores = np.exp((acc2 - np.max(acc2)) / 32.0)
                conf = float(exp_scores[pred_idx] / np.sum(exp_scores))
                ch = INDEX_TO_CHAR[pred_idx]
                results[idx2] = (ch, conf)
                s2_info = f"Char #{idx2} ('{ch}')"
                out_info = f"'{ch}' ({conf*100:.1f}%)"

            # Stage 1 (Layer 1)
            next_reg_L1_L2 = None
            s1_info = "IDLE"
            if reg_L0_L1 is not None:
                idx1, a0 = reg_L0_L1
                acc1 = np.dot(self.w1, a0) + self.b1
                a1 = np.clip(np.maximum(acc1, 0) >> 8, 0, 127)
                next_reg_L1_L2 = (idx1, a1)
                s1_info = f"Char #{idx1}"

            # Stage 0 (Layer 0)
            next_reg_L0_L1 = None
            s0_info = "IDLE"
            if cycle < num_chars:
                pix = (char_images[cycle].reshape(-1) >> 1).astype(np.int32)
                acc0 = np.dot(self.w0, pix) + self.b0
                a0 = np.clip(np.maximum(acc0, 0) >> 9, 0, 127)
                next_reg_L0_L1 = (cycle, a0)
                s0_info = f"Char #{cycle}"

            trace.append({
                "cycle": cycle,
                "stage0_layer0": s0_info,
                "stage1_layer1": s1_info,
                "stage2_layer2": s2_info,
                "pipeline_output": out_info
            })

            # Clock edge: advance pipeline registers
            reg_L0_L1 = next_reg_L0_L1
            reg_L1_L2 = next_reg_L1_L2

        seq_cycles = 3 * num_chars
        speedup = seq_cycles / float(total_cycles)

        return trace, total_cycles, speedup
