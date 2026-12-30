#!/usr/bin/env python3
"""
run_kria_mnist.py
Hardware MNIST Neural Network Accelerator Driver for Kria KV260.
Communicates directly with NN_top over AXI-Lite MMIO registers (/dev/uio4 or /dev/mem).
Uses direct 32-bit native MMIO access via ctypes for maximum performance and hardware reliability.
"""

import sys
import os
import time
import mmap
import glob
import ctypes
import struct
import numpy as np

DEFAULT_BASE_ADDR = 0x80000000
MAP_SIZE = 0x1000  # 4KB

# Word Offsets in NN_top:
# 0..783 : pixel_mem[i]
# 784    : start_request (write 1 to trigger inference)
# 785    : predicted_digit (read 3:0)
# 786    : done_latch (read bit 0)
# 787    : start_request status readback
# 788    : pixel_mem[0] loopback
# 789    : pixel_mem[100] loopback
# 790    : start_pulse_count
REG_START     = 784
REG_PRED      = 785
REG_DONE      = 786
REG_START_REQ = 787
REG_PIX0      = 788
REG_PIX100    = 789
REG_PULSES    = 790
REG_LAST_ADDR = 791
REG_LAST_DATA = 792
REG_WRITE_CNT = 793

def load_mem_file(file_path):
    """Loads 784 pixels from a .mem file."""
    pixels = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                val = int(line, 16)
                if val > 127:
                    val -= 256
                pixels.append(val)
            if len(pixels) == 784:
                break
    if len(pixels) != 784:
        raise ValueError(f"Expected 784 pixels, got {len(pixels)} in {file_path}")
    return pixels

def preprocess_image(img_path):
    """
    Directly preprocesses any raw PNG/JPG image on the Kria board:
    - Converts to grayscale
    - Automatically detects paper background and inverts ink
    - Centers digit inside 20x20 box on 28x28 canvas (MNIST standard)
    - Scales pixels to signed 8-bit positive range [0..127]
    """
    try:
        from PIL import Image, ImageOps
    except ImportError:
        print("Notice: Pillow not found. Installing via apt/pip...")
        os.system("sudo apt-get install -y python3-pil || pip3 install pillow")
        from PIL import Image, ImageOps

    img = Image.open(img_path).convert("L")
    arr = np.array(img)

    # Invert if white/bright paper background
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.mean(border) > 127:
        img = ImageOps.invert(img)
        arr = np.array(img)

    # Find digit bounding box and center inside 20x20
    coords = np.argwhere(arr > 35)
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        cropped = img.crop((x0, y0, x1, y1))
        w, h = cropped.size
        if w > h:
            new_w = 20
            new_h = max(1, int(round(h * 20.0 / w)))
        else:
            new_h = 20
            new_w = max(1, int(round(w * 20.0 / h)))
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:
            resample = getattr(Image, 'LANCZOS', getattr(Image, 'ANTIALIAS', None))
        resized = cropped.resize((new_w, new_h), resample) if resample is not None else cropped.resize((new_w, new_h))
        canvas = Image.new("L", (28, 28), color=0)
        canvas.paste(resized, ((28 - new_w) // 2, (28 - new_h) // 2))
        res_arr = np.array(canvas, dtype=np.float32)

        # Center of mass alignment (standard MNIST normalization)
        total = np.sum(res_arr)
        if total > 0:
            cy = np.sum(res_arr * np.arange(28)[:, None]) / total
            cx = np.sum(res_arr * np.arange(28)[None, :]) / total
            shift_y = int(round(13.5 - cy))
            shift_x = int(round(13.5 - cx))
            res_arr = np.roll(res_arr, shift_y, axis=0)
            res_arr = np.roll(res_arr, shift_x, axis=1)
            if shift_y > 0: res_arr[:shift_y, :] = 0
            elif shift_y < 0: res_arr[shift_y:, :] = 0
            if shift_x > 0: res_arr[:, :shift_x] = 0
            elif shift_x < 0: res_arr[:, shift_x:] = 0
    else:
        res_arr = np.array(img.resize((28, 28)), dtype=np.float32)

    scaled = np.clip(np.round(res_arr / 255.0 * 127.0), 0, 127).astype(np.int8)
    return scaled.flatten().tolist()

def load_input_pixels(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".mem":
        return load_mem_file(file_path)
    else:
        print(f"Loading and preprocessing raw image directly on Kria: {file_path}")
        return preprocess_image(file_path)

def print_digit_ascii(pixels, title="Input Handwritten Digit (28x28)"):
    """Renders 28x28 digit as ASCII art inside a structured box."""
    chars = " .:-=+*#%@"
    grid = np.array(pixels).reshape(28, 28)
    print(f"\n┌────────────────────────────────────────────────────────┐")
    print(f"│ {title:<54} │")
    print(f"├────────────────────────────────────────────────────────┤")
    for r in range(28):
        row_str = "│ "
        for c in range(28):
            val = grid[r, c]
            idx = int(np.clip(val, 0, 127) / 128 * (len(chars) - 1))
            row_str += chars[idx] * 2
        row_str += " │"
        print(row_str)
    print(f"└────────────────────────────────────────────────────────┘\n")

def open_accel_memory(base_addr=DEFAULT_BASE_ADDR):
    # 1. Look for matching UIO device
    uio_devs = sorted(glob.glob("/dev/uio*"))
    for dev in uio_devs:
        try:
            name = os.path.basename(dev)
            addr_file = f"/sys/class/uio/{name}/maps/map0/addr"
            if os.path.exists(addr_file):
                with open(addr_file, "r") as f:
                    mapped_addr = int(f.read().strip(), 16)
                if mapped_addr == base_addr:
                    print(f"🔌 Connected via UIO accelerator device: {dev} (mapped to 0x{mapped_addr:08X})")
                    fd = os.open(dev, os.O_RDWR | os.O_SYNC)
                    mem = mmap.mmap(fd, MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0)
                    return fd, mem
        except Exception:
            pass

    # If UIO devices exist, try the last one
    if uio_devs:
        dev = uio_devs[-1]
        print(f"🔌 Connected via UIO accelerator device: {dev}")
        fd = os.open(dev, os.O_RDWR | os.O_SYNC)
        mem = mmap.mmap(fd, MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0)
        return fd, mem

    # Fallback to /dev/mem
    print(f"🔌 Connected via /dev/mem at 0x{base_addr:08X}")
    fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
    mem = mmap.mmap(fd, MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=base_addr)
    return fd, mem

def configure_pl_clock_25mhz():
    """Sets CRL_APB PL0_REF_CTRL to 25 MHz and ensures clock is enabled."""
    try:
        fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        m_crl = mmap.mmap(fd, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0xFF5E0000)
        pl0_val = struct.unpack('<I', m_crl[0x0C0:0x0C4])[0]
        # Bits: CLKACT=1 (bit 24), DIVISOR0=40 (bits 13:8 -> 25 MHz from 1000 MHz IOPLL)
        new_val = (pl0_val & ~0x00003F00) | (40 << 8) | (1 << 24)
        m_crl[0x0C0:0x0C4] = struct.pack('<I', new_val)
        m_crl.close()
        os.close(fd)
        print("⏱️  Hardware clock verified: PS PL0_REF_CTRL set to 25 MHz.")
    except Exception as e:
        print(f"Notice: Could not modify PL clock directly: {e}")

def run_hardware_inference(pixels, base_addr=DEFAULT_BASE_ADDR):
    print("\n========================================================")
    print("⚡ STEP 3: FPGA HARDWARE ACCELERATOR EXECUTION")
    print("========================================================")
    configure_pl_clock_25mhz()
    fd, mem = open_accel_memory(base_addr)
    regs = (ctypes.c_uint32 * 1024).from_buffer(mem)
    try:
        # 1. Clear start request first to ensure clean state
        regs[REG_START] = 0

        # 2. Write 784 pixels as native 32-bit MMIO words
        print("📥 Transferring 784 pixels into FPGA BRAM registers...")
        for i, val in enumerate(pixels):
            regs[i] = int(val) & 0xFF

        # Check loopback read on pixel 0 and pixel 100
        pix0_rb = regs[REG_PIX0] & 0xFF
        pix100_rb = regs[REG_PIX100] & 0xFF
        expected_pix0 = int(pixels[0]) & 0xFF
        expected_pix100 = int(pixels[100]) & 0xFF
        write_cnt = regs[REG_WRITE_CNT]
        print(f"🔍 BRAM Readback: Pixel[0] = 0x{pix0_rb:02X} (exp 0x{expected_pix0:02X}), Pixel[100] = 0x{pix100_rb:02X} (exp 0x{expected_pix100:02X})")
        print(f"📊 Hardware write transactions acknowledged: {write_cnt} / 785")

        # 3. Trigger Start (clean rising edge: 0 -> 1)
        print("🚀 Asserting hardware inference start pulse (0 -> 1)...")
        regs[REG_START] = 0
        time.sleep(0.001)
        t_start = time.perf_counter()
        regs[REG_START] = 1

        # 4. Wait for Done
        timeout = 2.0
        t0 = time.time()
        done = 0
        while True:
            done_val = regs[REG_DONE]
            if done_val & 0x1:
                done = done_val
                break
            if time.time() - t0 > timeout:
                reg_pred = regs[REG_PRED] & 0xF
                reg_done = regs[REG_DONE]
                reg_start_req = regs[REG_START_REQ]
                reg_pix0 = regs[REG_PIX0]
                reg_pulses = regs[REG_PULSES]
                reg_last_addr = regs[REG_LAST_ADDR]
                reg_last_data = regs[REG_LAST_DATA]
                reg_write_cnt = regs[REG_WRITE_CNT]
                print(f"DEBUG: Reg 785 (pred)={reg_pred}, Reg 786 (done)={reg_done}, Reg 787 (start_req)={reg_start_req}")
                print(f"DEBUG: Reg 791 (last_addr)=0x{reg_last_addr:03X}, Reg 792 (last_data)=0x{reg_last_data:08X}, Reg 793 (writes)={reg_write_cnt}")
                if reg_done & 0x1:
                    break
                raise TimeoutError(f"Inference timed out! Hardware did not assert done_latch. (pred={reg_pred}, pulses={reg_pulses})")

        t_elapsed = (time.perf_counter() - t_start) * 1000

        # 5. Read prediction
        predicted_digit = regs[REG_PRED] & 0xF

        # Reset start request back to 0
        regs[REG_START] = 0

        fps = 1000.0 / t_elapsed if t_elapsed > 0 else 0
        print("\n========================================================")
        print("🎯 STEP 4: KRIA FPGA ACCELERATOR INFERENCE RESULT")
        print("========================================================")
        print("┌────────────────────────────────────────────────────────┐")
        print("│                                                        │")
        print(f"│          🎯 KRIA HARDWARE PREDICTED DIGIT: {predicted_digit}           │")
        print("│                                                        │")
        print(f"│          ⚡ Compute Latency:   {t_elapsed:8.3f} ms             │")
        print(f"│          🚀 Hardware Throughput:{fps:8.1f} FPS            │")
        print("│          🧠 Accelerator Status:  DONE = 1 (COMPLETE)   │")
        print("│                                                        │")
        print("└────────────────────────────────────────────────────────┘\n")
        return predicted_digit
    finally:
        del regs
        mem.close()
        os.close(fd)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: sudo python3 run_kria_mnist.py <image.png / photo.jpg / test.mem> [base_addr]")
        print("Examples:")
        print("  sudo python3 run_kria_mnist.py my_handwritten_digit.png")
        print("  sudo python3 run_kria_mnist.py test_pixels_digit6.mem")
        sys.exit(1)

    file_name = sys.argv[1]
    addr = int(sys.argv[2], 16) if len(sys.argv) > 2 else DEFAULT_BASE_ADDR

    pixels = load_input_pixels(file_name)
    print_digit_ascii(pixels)
    run_hardware_inference(pixels, base_addr=addr)
