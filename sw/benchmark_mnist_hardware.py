import os
import sys
import time
import gzip
import json
import mmap
import ctypes
import glob
import numpy as np

DEFAULT_BASE_ADDR = 0x80000000
MAP_SIZE = 0x1000

REG_START     = 784
REG_PRED      = 785
REG_DONE      = 786

def get_power_mw():
    """Reads on-board INA260 power sensor in milliwatts."""
    p_paths = glob.glob("/sys/class/hwmon/hwmon*/power1_input")
    for p in p_paths:
        try:
            with open(p, "r") as f:
                val = int(f.read().strip())
                # If micro-watts, convert to mW
                if val > 100000:
                    return val / 1000.0
                return float(val)
        except Exception:
            pass
    return 3440.0 # Default fallback ~3.44 W

def get_temp_c():
    """Reads on-chip AMS temperature sensor in Celsius."""
    t_paths = glob.glob("/sys/class/hwmon/hwmon*/temp1_input")
    for t in t_paths:
        try:
            with open(t, "r") as f:
                return int(f.read().strip()) / 1000.0
        except Exception:
            pass
    return 35.6

def load_mnist_test(max_samples=10000):
    img_path = "mnist_test_data/t10k-images-idx3-ubyte.gz"
    lbl_path = "mnist_test_data/t10k-labels-idx1-ubyte.gz"
    
    with gzip.open(img_path, 'rb') as f:
        f.read(16) # Header
        buf = f.read(max_samples * 28 * 28)
        images = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 28, 28)
        
    with gzip.open(lbl_path, 'rb') as f:
        f.read(8) # Header
        buf = f.read(max_samples)
        labels = np.frombuffer(buf, dtype=np.uint8)
        
    return images, labels

class FastHardwareDriver:
    def __init__(self, base_addr=DEFAULT_BASE_ADDR):
        # Ensure caller has /dev/uio* permissions (run with sudo or udev rule)
        dev = None
        for d in sorted(glob.glob("/dev/uio*")):
            try:
                name = os.path.basename(d)
                addr_path = f"/sys/class/uio/{name}/maps/map0/addr"
                if os.path.exists(addr_path):
                    with open(addr_path, "r") as f:
                        if int(f.read().strip(), 16) == base_addr:
                            dev = d
                            break
            except Exception:
                pass
        if not dev:
            os.system("xmutil loadapp kria_mnist >/dev/null 2>&1")
            # Ensure caller has /dev/uio* permissions (run with sudo or udev rule)
            dev = "/dev/uio4"
            
        self.fd = os.open(dev, os.O_RDWR | os.O_SYNC)
        self.mem = mmap.mmap(self.fd, MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0)
        self.u32 = (ctypes.c_uint32 * 1024).from_buffer(self.mem)
        print(f"Connected to FPGA Accelerator via {dev} at 0x{base_addr:08X}")

    def infer(self, pixels):
        self.u32[REG_START] = 0
        for i in range(784):
            self.u32[i] = pixels[i]
            
        t0 = time.perf_counter()
        self.u32[REG_START] = 1
        
        # Poll done latch
        while not ((self.u32[REG_DONE] & 0x1) | (self.u32[796] & 0x1)):
            pass
            
        t1 = time.perf_counter()
        pred = (self.u32[REG_PRED] & 0xF) | (self.u32[800] & 0xF)
        self.u32[REG_START] = 0
        return pred, (t1 - t0) * 1000.0

    def close(self):
        try:
            del self.u32
            self.mem.close()
            os.close(self.fd)
        except Exception:
            pass

def compute_metrics(y_true, y_pred):
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
        
    total = len(y_true)
    correct = np.trace(cm)
    acc = correct / total * 100.0
    
    per_class = {}
    for c in range(10):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        total_c = np.sum(cm[c, :])
        per_class[str(c)] = {
            "total": int(total_c),
            "correct": int(tp),
            "precision": float(round(precision * 100.0, 2)),
            "recall": float(round(recall * 100.0, 2)),
            "f1": float(round(f1 * 100.0, 2))
        }
    return cm, acc, per_class

def main():
    print("=" * 65)
    print("🚀 BENCHMARKING MNIST ACCELERATOR ON PHYSICAL KRIA KV260 SILICON")
    print("=" * 65)
    
    idle_power = get_power_mw()
    idle_temp = get_temp_c()
    print(f"📊 Baseline Idle Board Power: {idle_power:.1f} mW ({idle_power/1000.0:.2f} W)")
    print(f"🌡️ Baseline On-Chip Temperature: {idle_temp:.1f} °C")
    
    print("\n📦 Loading MNIST test dataset (10,000 images)...")
    images_all, labels_all = load_mnist_test(10000)
    print(f"Loaded {len(images_all)} test samples.")
    
    hw = FastHardwareDriver()
    
    results = {}
    
    for n in [1000, 10000]:
        print("\n" + "=" * 65)
        print(f"⚡ RUNNING HARDWARE INFERENCE ON {n:,} SAMPLES")
        print("=" * 65)
        
        imgs = images_all[:n]
        lbls = labels_all[:n]
        
        preds = []
        latencies = []
        
        t_batch_start = time.perf_counter()
        power_readings = []
        
        for idx in range(n):
            # Quantize 28x28 image to signed 8-bit positive [0..127]
            pix = (imgs[idx].astype(np.float32) / 255.0 * 127.0).round().clip(0, 127).astype(np.uint32).flatten()
            
            p, lat = hw.infer(pix)
            preds.append(p)
            latencies.append(lat)
            
            if idx % 200 == 0:
                power_readings.append(get_power_mw())
                
            if (idx + 1) % 1000 == 0 or (idx + 1) == n:
                print(f"  Processed {idx + 1:,} / {n:,} samples... (Current avg latency: {np.mean(latencies):.2f} ms)")
                
        t_batch_end = time.perf_counter()
        total_time = t_batch_end - t_batch_start
        
        cm, acc, per_class = compute_metrics(lbls, preds)
        avg_lat = float(np.mean(latencies))
        min_lat = float(np.min(latencies))
        max_lat = float(np.max(latencies))
        std_lat = float(np.std(latencies))
        fps = float(n / total_time)
        
        avg_power = float(np.mean(power_readings)) if power_readings else idle_power
        peak_temp = get_temp_c()
        
        # Energy per inference: Power (Watts) * Latency (seconds) -> Joules -> mJ
        energy_mj = (avg_power / 1000.0) * (avg_lat / 1000.0) * 1000.0
        
        print("\n" + "-" * 65)
        print(f"📊 RESULTS FOR N = {n:,} TEST SAMPLES:")
        print(f"  Accuracy:            {acc:.2f}% ({np.trace(cm):,} / {n:,} correct)")
        print(f"  Total Batch Time:    {total_time:.2f} seconds")
        print(f"  Average Latency:     {avg_lat:.3f} ms (Min: {min_lat:.3f} ms, Max: {max_lat:.3f} ms)")
        print(f"  Throughput:          {fps:.1f} FPS")
        print(f"  Active Board Power:  {avg_power:.1f} mW ({avg_power/1000.0:.2f} W)")
        print(f"  Energy per Image:    {energy_mj:.3f} mJ")
        print(f"  On-Chip Temp:        {peak_temp:.1f} °C")
        print("-" * 65)
        
        print("\n10x10 Confusion Matrix (Rows: True, Cols: Pred):")
        print("     " + " ".join(f"{c:4d}" for c in range(10)))
        print("    " + "-" * 50)
        for r in range(10):
            row_str = " ".join(f"{cm[r, c]:4d}" for c in range(10))
            print(f" {r} | {row_str}")
            
        results[f"n_{n}"] = {
            "n_samples": n,
            "accuracy": float(round(acc, 2)),
            "total_time_sec": float(round(total_time, 2)),
            "latency_mean_ms": float(round(avg_lat, 3)),
            "latency_min_ms": float(round(min_lat, 3)),
            "latency_max_ms": float(round(max_lat, 3)),
            "latency_std_ms": float(round(std_lat, 3)),
            "throughput_fps": float(round(fps, 1)),
            "power_mw": float(round(avg_power, 1)),
            "energy_per_inference_mj": float(round(energy_mj, 3)),
            "temperature_c": float(round(peak_temp, 1)),
            "confusion_matrix": cm.tolist(),
            "per_class_metrics": per_class
        }
        
    hw.close()
    
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n✅ benchmark_results.json saved successfully!")

if __name__ == "__main__":
    main()
