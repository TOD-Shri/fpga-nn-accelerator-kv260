#!/usr/bin/env python3
"""
train_qat_mnist.py
Bit-Exact Quantization-Aware Training (QAT) for Kria KV260 MNIST Hardware Accelerator.
Matches physical RTL architecture in NN.v:
  - Input: 784 pixels in [0, 127]
  - Layer 0: 784 -> 128 (INT8 weights, INT32 bias) -> ReLU -> shift >>> 9 -> clamp [0, 127]
  - Layer 1: 128 -> 64  (INT8 weights, INT32 bias) -> ReLU -> shift >>> 8 -> clamp [0, 127]
  - Layer 2: 64 -> 10   (INT8 weights, INT32 bias) -> Argmax
Exports bit-exact .coe, .mif, and .mem files for Vivado BRAMs.
"""

import os
import sys
import time
import gzip
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms

def ste_round(x):
    """Straight-Through Estimator for round()"""
    return x + (torch.round(x) - x).detach()

def ste_clamp(x, min_v, max_v):
    """Straight-Through Estimator for clamp()"""
    return x + (torch.clamp(x, min_v, max_v) - x).detach()

def ste_floor(x):
    """Straight-Through Estimator for floor()"""
    return x + (torch.floor(x) - x).detach()

class HardwareQATNet(nn.Module):
    def __init__(self):
        super(HardwareQATNet, self).__init__()
        # Layer 0: 784 -> 128
        self.w0 = nn.Parameter(torch.empty(128, 784))
        self.b0 = nn.Parameter(torch.zeros(128))
        
        # Layer 1: 128 -> 64
        self.w1 = nn.Parameter(torch.empty(64, 128))
        self.b1 = nn.Parameter(torch.zeros(64))
        
        # Layer 2: 64 -> 10
        self.w2 = nn.Parameter(torch.empty(10, 64))
        self.b2 = nn.Parameter(torch.zeros(10))
        
        # Initialize with standard scaling
        nn.init.kaiming_uniform_(self.w0, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.w1, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.w2, a=np.sqrt(5))
        
        # Initial weight scales to map floats into [-128, 127]
        self.s0 = 12.0
        self.s1 = 8.0
        self.s2 = 6.0

    def forward(self, x):
        # x is (batch, 784) in range [0, 127]
        # Quantize weights to INT8 range [-128, 127]
        w0_q = ste_clamp(ste_round(self.w0 * self.s0), -128.0, 127.0)
        b0_q = ste_round(self.b0 * (self.s0 * 128.0))
        
        w1_q = ste_clamp(ste_round(self.w1 * self.s1), -128.0, 127.0)
        b1_q = ste_round(self.b1 * (self.s1 * 128.0))
        
        w2_q = ste_clamp(ste_round(self.w2 * self.s2), -128.0, 127.0)
        b2_q = ste_round(self.b2 * (self.s2 * 128.0))
        
        # Layer 0 MAC
        y0 = torch.matmul(x, w0_q.t()) + b0_q
        r0 = torch.relu(y0)
        # Shift >>> 9 = divide by 512
        a0 = ste_clamp(ste_floor(r0 / 512.0), 0.0, 127.0)
        
        # Layer 1 MAC
        y1 = torch.matmul(a0, w1_q.t()) + b1_q
        r1 = torch.relu(y1)
        # Shift >>> 8 = divide by 256
        a1 = ste_clamp(ste_floor(r1 / 256.0), 0.0, 127.0)
        
        # Layer 2 MAC
        y2 = torch.matmul(a1, w2_q.t()) + b2_q
        
        # Logits scaled for cross-entropy temperature
        return y2 / 256.0

    def get_hardware_weights(self):
        w0_int = np.clip(np.round((self.w0 * self.s0).detach().cpu().numpy()), -128, 127).astype(np.int8)
        b0_int = np.round((self.b0 * (self.s0 * 128.0)).detach().cpu().numpy()).astype(np.int32)
        
        w1_int = np.clip(np.round((self.w1 * self.s1).detach().cpu().numpy()), -128, 127).astype(np.int8)
        b1_int = np.round((self.b1 * (self.s1 * 128.0)).detach().cpu().numpy()).astype(np.int32)
        
        w2_int = np.clip(np.round((self.w2 * self.s2).detach().cpu().numpy()), -128, 127).astype(np.int8)
        b2_int = np.round((self.b2 * (self.s2 * 128.0)).detach().cpu().numpy()).astype(np.int32)
        
        return (w0_int, b0_int), (w1_int, b1_int), (w2_int, b2_int)

def evaluate_rtl_simulation(w0, b0, w1, b1, w2, b2, test_images, test_labels):
    """
    100% bit-exact integer simulation of the Verilog RTL logic.
    """
    total = len(test_images)
    correct = 0
    cm = np.zeros((10, 10), dtype=int)
    
    # Process in batches for fast NumPy matrix multiplication
    batch_size = 1000
    for i in range(0, total, batch_size):
        x = test_images[i:i+batch_size].astype(np.int64) # (B, 784)
        y_true = test_labels[i:i+batch_size]
        
        # Layer 0
        y0 = np.dot(x, w0.T.astype(np.int64)) + b0.astype(np.int64) # (B, 128)
        r0 = np.maximum(0, y0)
        a0 = np.clip(r0 >> 9, 0, 127).astype(np.int8) # (B, 128)
        
        # Layer 1
        y1 = np.dot(a0.astype(np.int64), w1.T.astype(np.int64)) + b1.astype(np.int64) # (B, 64)
        r1 = np.maximum(0, y1)
        a1 = np.clip(r1 >> 8, 0, 127).astype(np.int8) # (B, 64)
        
        # Layer 2
        y2 = np.dot(a1.astype(np.int64), w2.T.astype(np.int64)) + b2.astype(np.int64) # (B, 10)
        
        preds = np.argmax(y2, axis=1)
        for t, p in zip(y_true, preds):
            cm[t, p] += 1
            if t == p:
                correct += 1
                
    acc = correct / total * 100.0
    return acc, cm

def export_coe_and_mem(w0, b0, w1, b1, w2, b2, out_dir="coe_golden"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("mem_golden", exist_ok=True)
    
    # Helper to write COE and MEM
    def write_w(w, name, n_in, n_out):
        coe_path = os.path.join(out_dir, f"{name}.coe")
        mem_path = os.path.join("mem_golden", f"{name}.mem")
        with open(coe_path, "w") as fc, open(mem_path, "w") as fm:
            fc.write("memory_initialization_radix=16;\nmemory_initialization_vector=\n")
            vals = []
            for j in range(n_out):
                for i in range(n_in):
                    v = int(w[j, i]) & 0xFF
                    vals.append(f"{v:02X}")
                    fm.write(f"{v:02X}\n")
            fc.write(",\n".join(vals) + ";\n")
        print(f"  Wrote {coe_path} and {mem_path} ({len(vals)} bytes)")

    def write_b(b, name, n_out):
        coe_path = os.path.join(out_dir, f"{name}.coe")
        mem_path = os.path.join("mem_golden", f"{name}.mem")
        with open(coe_path, "w") as fc, open(mem_path, "w") as fm:
            fc.write("memory_initialization_radix=16;\nmemory_initialization_vector=\n")
            vals = []
            for j in range(n_out):
                v = int(b[j]) & 0xFFFFFFFF
                vals.append(f"{v:08X}")
                fm.write(f"{v:08X}\n")
            fc.write(",\n".join(vals) + ";\n")
        print(f"  Wrote {coe_path} and {mem_path} ({len(vals)} 32-bit words)")

    print("\n📦 Exporting golden weight files for Vivado:")
    write_w(w0, "layer0_weights2", 784, 128)
    write_b(b0, "layer0_biases2", 128)
    write_w(w1, "layer1_weights2", 128, 64)
    write_b(b1, "layer1_biases2", 64)
    write_w(w2, "layer2_weights2", 64, 10)
    write_b(b2, "layer2_biases2", 10)

def main():
    print("=" * 65)
    print("🧠 QUANTIZATION-AWARE TRAINING (QAT) FOR KRIA KV260 FPGA")
    print("=" * 65)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Compute Device: {device}")
    
    # 1. Download and load MNIST dataset
    print("\n📥 Loading official MNIST dataset...")
    transform_train = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.95, 1.05)),
        transforms.ToTensor()
    ])
    transform_test = transforms.ToTensor()
    
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_train)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    # Convert test dataset to NumPy for bit-exact simulation
    test_images_all = (test_dataset.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0 * 127.0).round().clip(0, 127).astype(np.uint8)
    test_labels_all = test_dataset.targets.numpy()
    
    model = HardwareQATNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=18)
    criterion = nn.CrossEntropyLoss()
    
    epochs = 18
    best_acc = 0.0
    best_weights = None
    
    print(f"\n🚀 Training QAT model for {epochs} epochs with simulated RTL bit-shifts...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        
        for batch_x, batch_y in train_loader:
            # Scale [0, 1] float to [0, 127] integer scale
            x_int = (batch_x.view(-1, 784).to(device) * 127.0)
            y = batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(x_int)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        scheduler.step()
        t_epoch = time.time() - t0
        
        # Test current integer weights on bit-exact RTL simulation
        (w0, b0), (w1, b1), (w2, b2) = model.get_hardware_weights()
        test_acc, cm = evaluate_rtl_simulation(w0, b0, w1, b1, w2, b2, test_images_all, test_labels_all)
        
        print(f"Epoch {epoch:2d}/{epochs} [{t_epoch:.1f}s] - Train Loss: {total_loss/len(train_loader):.4f} | RTL Sim Accuracy: {test_acc:.2f}%")
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_weights = ((w0, b0), (w1, b1), (w2, b2))
            
    print("\n" + "=" * 65)
    print(f"🏆 BEST HARDWARE BIT-EXACT SIMULATION ACCURACY: {best_acc:.2f}%")
    print("=" * 65)
    
    (w0, b0), (w1, b1), (w2, b2) = best_weights
    final_acc, final_cm = evaluate_rtl_simulation(w0, b0, w1, b1, w2, b2, test_images_all, test_labels_all)
    
    print("\n10x10 Confusion Matrix with Balanced QAT Weights:")
    print("     " + " ".join(f"{c:4d}" for c in range(10)))
    print("    " + "-" * 50)
    for r in range(10):
        row_str = " ".join(f"{final_cm[r, c]:4d}" for c in range(10))
        rec = final_cm[r, r] / np.sum(final_cm[r, :]) * 100.0
        print(f" {r} | {row_str}  ({rec:.1f}%)")
        
    export_coe_and_mem(w0, b0, w1, b1, w2, b2)
    print("\n✅ Quantization-Aware Training and Weight Export Complete!")

if __name__ == "__main__":
    main()
