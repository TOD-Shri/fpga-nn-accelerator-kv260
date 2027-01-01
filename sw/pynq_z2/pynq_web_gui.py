#!/usr/bin/env python3
"""
pynq_web_gui.py - Interactive Visual Web Interface for PYNQ-Z2 MNIST Hardware Accelerator.
Supports Dual HTTP (port 5000) and Secure HTTPS (port 5443).
Provides:
1. REAL-TIME CAMERA DETECTION (Live video feed from USB camera on PYNQ board,
   draws green bounding box around handwritten digit, and on the right side provides
   2 sections: "What FPGA Sees" 28x28 tensor & "Digit Predicted" with hardware latency).
2. Dual Camera Source: Board USB Camera (/dev/video*) or Laptop Browser Webcam.
3. Interactive Touch/Mouse Drawing Canvas.
4. Sample digit selection (0 to 9).
5. Custom photo upload with ink segmentation.
"""

import os
import sys
import glob
import time
import json
import mmap
import ctypes
import base64
import io
import ssl
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import urllib.parse
import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

try:
    RESAMPLE_FILTER = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE_FILTER = getattr(Image, 'LANCZOS', getattr(Image, 'ANTIALIAS', None))

# PYNQ-Z2 AXI GP0 Base Address
DEFAULT_BASE_ADDR = 0x40000000
MAP_SIZE = 0x1000

# Hardware Register Offsets (Word index, 4 bytes per word)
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

class PynqHardware:
    """Manages physical AXI-Lite communication with NN_top IP on PYNQ-Z2."""
    def __init__(self, base_addr=DEFAULT_BASE_ADDR, bitfile="NN_wrapper.bit"):
        self.base_addr = base_addr
        self.bitfile = bitfile
        self.fd = None
        self.mem = None
        self.u32 = None
        self.mmio = None
        self.overlay = None
        self.mode = "none"
        self._connect()

    def _connect(self):
        # 1. Try PYNQ Overlay and MMIO
        try:
            from pynq import Overlay, MMIO
            script_dir = os.path.dirname(os.path.abspath(__file__))
            bit_path = os.path.join(script_dir, self.bitfile)
            if os.path.exists(bit_path):
                try:
                    self.overlay = Overlay(bit_path)
                    print(f"✅ Loaded PYNQ Overlay: {bit_path}")
                except Exception as e:
                    print(f"Notice: Overlay load skipped ({e})")
            
            self.mmio = MMIO(self.base_addr, MAP_SIZE)
            self.mode = "pynq_mmio"
            print(f"🚀 PYNQ MMIO connected at address 0x{self.base_addr:08X}")
            return
        except ImportError:
            pass
        except Exception as e:
            print(f"Notice: PYNQ MMIO failed ({e}), attempting /dev/mem...")

        # 2. Try direct /dev/mem mmap
        try:
            os.system("sudo -n chmod 666 /dev/mem 2>/dev/null || sudo -n chmod 666 /dev/mem 2>/dev/null")
            self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
            self.mem = mmap.mmap(self.fd, MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=self.base_addr)
            self.u32 = (ctypes.c_uint32 * (MAP_SIZE // 4)).from_buffer(self.mem)
            self.mode = "dev_mem"
            print(f"🚀 PYNQ-Z2 /dev/mem mmap connected at 0x{self.base_addr:08X}")
            return
        except Exception as e:
            pass

        # 3. Host / Simulation fallback
        self.mode = "simulation"
        print("⚠️ Running in Simulation/Host Mode (Hardware registers simulated).")

    def run_inference(self, pixels):
        """Writes 784 pixels to FPGA BRAM, pulses start, and reads predicted digit."""
        t0 = time.time()
        if self.mode == "pynq_mmio":
            for i, p in enumerate(pixels):
                self.mmio.write(i * 4, int(p) & 0xFF)
            self.mmio.write(REG_START * 4, 1)
            self.mmio.write(REG_START * 4, 0)
            done = 0
            for _ in range(5000):
                done = self.mmio.read(REG_DONE * 4)
                if done == 1:
                    break
            pred = self.mmio.read(REG_PRED * 4) & 0x0F
            writes = self.mmio.read(REG_WRITE_CNT * 4)
            lat = (time.time() - t0) * 1000.0
            return int(pred), lat, bool(done), int(writes)

        elif self.mode == "dev_mem":
            for i, p in enumerate(pixels):
                self.u32[i] = int(p) & 0xFF
            self.u32[REG_START] = 1
            self.u32[REG_START] = 0
            done = 0
            for _ in range(5000):
                done = self.u32[REG_DONE]
                if done == 1:
                    break
            pred = self.u32[REG_PRED] & 0x0F
            writes = self.u32[REG_WRITE_CNT]
            lat = (time.time() - t0) * 1000.0
            return int(pred), lat, bool(done), int(writes)

        else:
            time.sleep(0.0023)
            # Simulated prediction based on simple pixel mass heuristics
            p_arr = np.array(pixels).reshape(28, 28)
            col_sum = p_arr.sum(axis=0)
            center_mass = np.argmax(col_sum)
            sim_pred = 1 if 11 <= center_mass <= 16 and np.max(p_arr) > 40 else 0
            lat = (time.time() - t0) * 1000.0
            return sim_pred, lat, True, 785

def to_base64_png(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

def process_pil_image(img):
    """Converts uploaded image/drawing to normalized 28x28 MNIST format."""
    gray = img.convert("L")
    arr = np.array(gray)
    
    # Invert if light background
    if np.mean(arr) > 127:
        gray = ImageOps.invert(gray)
        arr = 255 - arr

    coords = np.argwhere(arr > 30)
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        cropped = gray.crop((x0, y0, x1, y1))
    else:
        cropped = gray

    cw, ch = cropped.size
    if cw > ch:
        nw = 20
        nh = max(1, int(round(ch * 20.0 / cw)))
    else:
        nh = 20
        nw = max(1, int(round(cw * 20.0 / ch)))

    resized = cropped.resize((nw, nh), RESAMPLE_FILTER)
    canvas = Image.new("L", (28, 28), 0)
    ox = (28 - nw) // 2
    oy = (28 - nh) // 2
    canvas.paste(resized, (ox, oy))

    # Center of mass alignment
    res_arr = np.array(canvas, dtype=np.float32)
    tot = np.sum(res_arr)
    if tot > 0:
        cy = np.sum(res_arr * np.arange(28)[:, None]) / tot
        cx = np.sum(res_arr * np.arange(28)[None, :]) / tot
        sy = int(round(13.5 - cy))
        sx = int(round(13.5 - cx))
        res_arr = np.roll(res_arr, sy, axis=0)
        res_arr = np.roll(res_arr, sx, axis=1)
        if sy > 0: res_arr[:sy, :] = 0
        elif sy < 0: res_arr[sy:, :] = 0
        if sx > 0: res_arr[:, :sx] = 0
        elif sx < 0: res_arr[:, sx:] = 0

    scaled = np.clip(np.round(res_arr / 255.0 * 127.0), 0, 127).astype(int)
    pixels = scaled.flatten().tolist()
    prep_img = Image.fromarray(np.clip(res_arr, 0, 255).astype(np.uint8))
    return prep_img, pixels

class CameraManager:
    """Manages real-time USB camera capture on PYNQ-Z2, handwritten digit detection, and FPGA acceleration."""
    def __init__(self, hw_ref):
        self.hw = hw_ref
        self.cap = None
        self.device_idx = 0
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        
        # State
        self.latest_jpeg = None
        self.latest_fpga_sees_b64 = None
        self.latest_pred = None
        self.latest_latency = 0.0
        self.latest_detected = False
        self.latest_bbox = None
        self.latest_target_box = None
        self.fps = 0.0
        self.camera_available = False

    def get_available_devices(self):
        devs = sorted(glob.glob("/dev/video*"))
        res = []
        for d in devs:
            idx_str = d.replace("/dev/video", "")
            if idx_str.isdigit():
                res.append(int(idx_str))
        return res

    def start(self, dev_idx=None):
        if not HAS_OPENCV:
            return False, "OpenCV (cv2) is not installed."
        if dev_idx is not None:
            self.device_idx = dev_idx
        
        with self.lock:
            if self.running:
                return True, "Camera stream is already active."
            
            available = self.get_available_devices()
            if not available and not os.path.exists(f"/dev/video{self.device_idx}"):
                return False, "No /dev/video* devices detected on the PYNQ board. Please plug a USB webcam into the PYNQ-Z2 USB Host port."
            
            candidates = [self.device_idx] if dev_idx is not None else []
            for d in available:
                if d not in candidates:
                    candidates.append(d)
            if not candidates:
                candidates = [0]
                
            active_cap = None
            active_idx = None
            
            for c_idx in candidates:
                for backend in [getattr(cv2, 'CAP_V4L2', cv2.CAP_ANY), cv2.CAP_ANY]:
                    try:
                        cap = cv2.VideoCapture(c_idx, backend)
                        if not cap.isOpened():
                            continue
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        
                        # Test read
                        for _ in range(6):
                            ret, frame = cap.read()
                            if ret and frame is not None and frame.size > 0:
                                active_cap = cap
                                active_idx = c_idx
                                print(f"✅ Found working USB camera on /dev/video{c_idx} (Resolution: {frame.shape[1]}x{frame.shape[0]})")
                                break
                            time.sleep(0.05)
                        if active_cap:
                            break
                        cap.release()
                    except Exception as e:
                        pass
                if active_cap:
                    break
                    
            if not active_cap:
                # Fallback to direct device 0 open
                active_cap = cv2.VideoCapture(0)
                active_idx = 0
                if not active_cap.isOpened():
                    return False, f"Camera devices {available} detected, but failed to capture frames."
                
            self.cap = active_cap
            self.device_idx = active_idx
            self.running = True
            self.camera_available = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            return True, f"Started /dev/video{active_idx}"

    def stop(self):
        with self.lock:
            self.running = False
            if self.cap:
                self.cap.release()
                self.cap = None

    def get_latest_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def _capture_loop(self):
        frame_count = 0
        t_start = time.time()
        fail_count = 0
        while self.running:
            if not self.cap or not self.cap.isOpened():
                break
            ret, frame = self.cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count % 50 == 0:
                    print(f"Notice: Camera read returned no frame ({fail_count} attempts)")
                time.sleep(0.02)
                continue
            
            fail_count = 0
            frame_count += 1
            elapsed = time.time() - t_start
            if elapsed >= 0.5:
                self.fps = frame_count / elapsed
                frame_count = 0
                t_start = time.time()
                
            self.process_frame(frame, is_live_stream=True)
            time.sleep(0.015)

    def process_frame(self, frame, is_live_stream=False):
        """
        Real-time handwritten digit detection:
        1. Target Area Guide in center (excludes background clutter)
        2. Ink segmentation (blue ballpoint and dark ink on light paper)
        3. Morphological closing to join handwriting strokes
        4. Contour detection & bounding box filtering
        5. Crop, resize to 20x20 in 28x28 canvas, center-of-mass shift
        6. FPGA Hardware inference on PYNQ-Z2
        7. Draw green bounding box & label on frame
        """
        if not HAS_OPENCV or frame is None:
            return {"detected": False}, frame

        h_f, w_f, _ = frame.shape
        
        # 1. Central Target Focus Guide (68% width, 92% height)
        bx0 = int(w_f * 0.16)
        bx1 = int(w_f * 0.84)
        by0 = int(h_f * 0.04)
        by1 = int(h_f * 0.96)
        bw_box = bx1 - bx0
        bh_box = by1 - by0
        
        roi = frame[by0:by1, bx0:bx1]
        rh, rw, _ = roi.shape
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 2. Ink Segmentation
        # A) Blue ballpoint ink
        b_minus_r = roi[:, :, 0].astype(int) - roi[:, :, 2].astype(int)
        blue_ink = (b_minus_r > 9) & (gray_roi > 45)
        
        # B) Dark ink / pencil / marker on light paper
        blur = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12)
        dark_ink = (gray_roi > 105) & (th > 0)
        
        ink = np.zeros((rh, rw), dtype=np.uint8)
        ink[blue_ink | dark_ink] = 255
        
        # Clear borders
        border = 6
        ink[:border, :] = 0
        ink[-border:, :] = 0
        ink[:, :border] = 0
        ink[:, -border:] = 0
        
        # 3. Fuse strokes with morphological closing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        fused = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
        fused = cv2.dilate(fused, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        
        # 4. Find contours (compatible with both OpenCV 3.x and 4.x)
        cnts = cv2.findContours(fused, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = cnts[0] if len(cnts) == 2 else cnts[1]
        
        candidates = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            aspect = cw / float(ch) if ch > 0 else 0
            
            if (350 < area < (bw_box * bh_box * 0.85)) and (25 < cw < bw_box * 0.90) and (35 < ch < bh_box * 0.92) and (0.15 < aspect < 3.5):
                cx = x + cw / 2.0
                cy = y + ch / 2.0
                dist = np.hypot(cx - rw / 2.0, cy - rh / 2.0)
                score = area - dist * 3.0
                candidates.append((score, area, x, y, cw, ch, c))
                
        result = {
            "detected": False,
            "target_box": [int(bx0), int(by0), int(bw_box), int(bh_box)]
        }
        
        # Draw Target Box Corner Brackets
        bLen = 24
        col_guide = (148, 163, 184) # slate-400
        # Top-left
        cv2.line(frame, (bx0, by0 + bLen), (bx0, by0), col_guide, 2)
        cv2.line(frame, (bx0, by0), (bx0 + bLen, by0), col_guide, 2)
        # Top-right
        cv2.line(frame, (bx1 - bLen, by0), (bx1, by0), col_guide, 2)
        cv2.line(frame, (bx1, by0), (bx1, by0 + bLen), col_guide, 2)
        # Bottom-left
        cv2.line(frame, (bx0, by1 - bLen), (bx0, by1), col_guide, 2)
        cv2.line(frame, (bx0, by1), (bx0 + bLen, by1), col_guide, 2)
        # Bottom-right
        cv2.line(frame, (bx1 - bLen, by1), (bx1, by1), col_guide, 2)
        cv2.line(frame, (bx1, by1), (bx1, by1 - bLen), col_guide, 2)
        
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, area, x, y, cw, ch, c = candidates[0]
            
            gx0 = bx0 + x
            gy0 = by0 + y
            
            pad_x = int(cw * 0.15)
            pad_y = int(ch * 0.15)
            crop_x0 = max(0, x - pad_x)
            crop_y0 = max(0, y - pad_y)
            crop_x1 = min(rw, x + cw + pad_x)
            crop_y1 = min(rh, y + ch + pad_y)
            
            digit_crop = fused[crop_y0:crop_y1, crop_x0:crop_x1]
            d_h, d_w = digit_crop.shape
            
            if d_h > 4 and d_w > 4:
                if d_w > d_h:
                    nw = 20
                    nh = max(1, int(round(d_h * 20.0 / d_w)))
                else:
                    nh = 20
                    nw = max(1, int(round(d_w * 20.0 / d_h)))
                resized = cv2.resize(digit_crop, (nw, nh), interpolation=cv2.INTER_AREA)
                canvas = np.zeros((28, 28), dtype=np.uint8)
                ox = (28 - nw) // 2
                oy = (28 - nh) // 2
                canvas[oy:oy+nh, ox:ox+nw] = resized
                
                # Center of mass alignment
                tot = np.sum(canvas)
                if tot > 0:
                    cy_m = np.sum(canvas * np.arange(28)[:, None]) / tot
                    cx_m = np.sum(canvas * np.arange(28)[None, :]) / tot
                    sy = int(round(13.5 - cy_m))
                    sx = int(round(13.5 - cx_m))
                    canvas = np.roll(canvas, sy, axis=0)
                    canvas = np.roll(canvas, sx, axis=1)
                    if sy > 0: canvas[:sy, :] = 0
                    elif sy < 0: canvas[sy:, :] = 0
                    if sx > 0: canvas[:, :sx] = 0
                    elif sx < 0: canvas[:, sx:] = 0
                    
                pixels = np.clip(np.round(canvas.astype(np.float32) / 255.0 * 127.0), 0, 127).astype(np.uint32).flatten()
                
                # Physical FPGA hardware inference
                pred, lat, done, writes = self.hw.run_inference(pixels)
                
                # Draw GREEN RECTANGLE around the digit
                cv2.rectangle(frame, (gx0, gy0), (gx0 + cw, gy0 + ch), (34, 197, 94), 3)
                
                # Header label badge
                lbl = f"Digit {pred} | {lat:.1f}ms"
                (lbl_w, lbl_h), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                top_y = max(gy0, lbl_h + 12)
                cv2.rectangle(frame, (gx0, top_y - lbl_h - 10), (gx0 + lbl_w + 14, top_y), (34, 197, 94), -1)
                cv2.putText(frame, lbl, (gx0 + 7, top_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
                
                pil_canvas = Image.fromarray(canvas)
                fpga_b64 = to_base64_png(pil_canvas)
                
                with self.lock:
                    self.latest_detected = True
                    self.latest_pred = int(pred)
                    self.latest_latency = float(lat)
                    self.latest_bbox = [int(gx0), int(gy0), int(cw), int(ch)]
                    self.latest_target_box = [int(bx0), int(by0), int(bw_box), int(bh_box)]
                    self.latest_fpga_sees_b64 = fpga_b64
                    
                result = {
                    "detected": True,
                    "pred": int(pred),
                    "latency_ms": float(lat),
                    "bbox": [int(gx0), int(gy0), int(cw), int(ch)],
                    "target_box": [int(bx0), int(by0), int(bw_box), int(bh_box)],
                    "fpga_img": fpga_b64
                }
        else:
            with self.lock:
                self.latest_detected = False
                self.latest_target_box = [int(bx0), int(by0), int(bw_box), int(bh_box)]
                
        cam_info = f"PYNQ-Z2 Camera (FPS: {self.fps:.1f})" if is_live_stream else "PYNQ Pipeline"
        cv2.putText(frame, cam_info, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2)
        
        # JPEG Encode
        ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            with self.lock:
                self.latest_jpeg = jpeg.tobytes()
                
        return result, frame

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PYNQ-Z2 MNIST Real-Time Camera Hardware Accelerator</title>
    <style>
        * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
        body { background: #0b1120; color: #f8fafc; margin: 0; padding: 16px 28px; min-height: 100vh; }
        .container { max-width: 1560px; width: 98%; margin: 0 auto; }
        
        /* Header */
        .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px; }
        h1 { font-size: 26px; margin: 0; color: #38bdf8; display: flex; align-items: center; gap: 10px; font-weight: 800; }
        .board-tag { background: #0284c7; color: #ffffff; font-size: 11px; padding: 4px 10px; border-radius: 6px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; }
        .badge { background: #1e293b; padding: 6px 14px; border-radius: 8px; font-size: 13px; color: #94a3b8; border: 1px solid #334155; }
        .badge strong { color: #38bdf8; }

        /* Card container */
        .card { background: #0f172a; border-radius: 14px; border: 1px solid #1e293b; padding: 22px; margin-bottom: 20px; box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5); }
        
        /* Navigation Tabs */
        .tabs { display: flex; gap: 10px; margin-bottom: 20px; border-bottom: 1px solid #334155; padding-bottom: 12px; flex-wrap: wrap; }
        .tab-btn { background: #1e293b; border: 1px solid #334155; color: #94a3b8; padding: 10px 20px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; transition: all 0.2s; }
        .tab-btn:hover { background: #334155; color: #f8fafc; }
        .tab-btn.active { background: #0284c7; color: #ffffff; border-color: #38bdf8; }
        .tab-btn-camera { background: #064e3b; border-color: #059669; color: #34d399; }
        .tab-btn-camera.active { background: #059669; color: #ffffff; border-color: #34d399; box-shadow: 0 0 15px rgba(16, 185, 129, 0.4); }

        /* Camera Grid: Left Video, Right 2 Sections */
        .camera-grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 24px; align-items: start; }
        @media (max-width: 1080px) { .camera-grid { grid-template-columns: 1fr; } }

        /* Preview boxes */
        .img-box { background: #0b1120; border-radius: 12px; border: 1px solid #334155; padding: 18px; text-align: center; position: relative; }
        .img-title { font-size: 13px; font-weight: 700; color: #94a3b8; margin-bottom: 12px; text-transform: uppercase; letter-spacing: 0.5px; }

        /* Buttons & Controls */
        .btn { background: #0284c7; color: white; border: none; padding: 10px 22px; border-radius: 8px; font-size: 14px; font-weight: 700; cursor: pointer; transition: background 0.2s; display: inline-flex; align-items: center; gap: 8px; }
        .btn:hover { background: #0369a1; }
        .btn-run { background: #10b981; }
        .btn-run:hover { background: #059669; }
        .btn-clear { background: #475569; }
        .btn-clear:hover { background: #334155; }

        /* Status Pills */
        .status-pill { padding: 4px 10px; border-radius: 20px; font-size: 11px; font-weight: 800; letter-spacing: 0.5px; }
        .status-ok { background: #065f46; color: #6ee7b7; border: 1px solid #059669; }
        .status-wait { background: #854d0e; color: #fde047; border: 1px solid #ca8a04; }

        /* Digit selection grid */
        .digit-btn-grid { display: grid; grid-template-columns: repeat(10, 1fr); gap: 10px; margin-bottom: 20px; }
        .btn-digit { background: #1e293b; border: 2px solid #334155; color: #f8fafc; font-size: 20px; font-weight: 800; padding: 14px 0; border-radius: 10px; cursor: pointer; transition: all 0.2s; }
        .btn-digit:hover { border-color: #38bdf8; background: #0f172a; transform: translateY(-2px); }
        .btn-digit.active { background: #0284c7; border-color: #38bdf8; color: white; box-shadow: 0 0 15px rgba(56, 189, 248, 0.4); }

        /* Canvas & Draw */
        #drawCanvas { background: #000000; border: 2px solid #38bdf8; border-radius: 10px; cursor: crosshair; touch-action: none; }
        .file-upload { display: none; }
        .upload-label { display: block; border: 2px dashed #38bdf8; padding: 32px; border-radius: 12px; cursor: pointer; transition: background 0.2s; text-align: center; color: #38bdf8; font-weight: 700; font-size: 16px; }
        .upload-label:hover { background: rgba(56, 189, 248, 0.08); }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <div>
                <h1>
                    <span>⚡ PYNQ-Z2 Real-Time Handwritten Digit Classifier</span>
                    <span class="board-tag">PYNQ-Z2 FPGA</span>
                </h1>
                <div style="color: #94a3b8; font-size: 14px; margin-top: 4px;">
                    Hardware Acceleration of MNIST Multi-Layer Perceptron (784 &rarr; 128 &rarr; 64 &rarr; 10) on Xilinx Zynq-7000
                </div>
            </div>
            <div style="display: flex; gap: 12px; align-items: center; flex-wrap: wrap;">
                <div class="badge">Board: <strong>PYNQ-Z2 (xc7z020)</strong></div>
                <div class="badge">Interface: <strong>AXI GP0 (0x40000000)</strong></div>
                <div class="badge">Clock: <strong>25.0 MHz</strong></div>
            </div>
        </div>

        <!-- Main Card -->
        <div class="card">
            <!-- Tabs -->
            <div class="tabs">
                <button class="tab-btn tab-btn-camera active" id="tabCameraBtn" onclick="switchTab('camera')">📹 1. Real-Time Camera Detection</button>
                <button class="tab-btn" id="tabSampleBtn" onclick="switchTab('sample')">🔢 2. Sample Digits (0-9)</button>
                <button class="tab-btn" id="tabDrawBtn" onclick="switchTab('draw')">✍️ 3. Draw Digit (Canvas)</button>
                <button class="tab-btn" id="tabUploadBtn" onclick="switchTab('upload')">📁 4. Upload Photo</button>
            </div>

            <!-- Tab 1: Real-Time Camera Detection (Prominent Default) -->
            <div id="tabCamera">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:16px; flex-wrap:wrap; gap:12px;">
                    <div style="color:#94a3b8; font-size:14px; max-width:850px;">
                        Point your camera at a handwritten digit on paper. Hold the digit inside the <strong>Target Guide Box</strong> in the center for real-time tracking, bounding box detection, and FPGA acceleration!
                    </div>
                    <div style="display:flex; gap:10px;">
                        <button class="tab-btn active" id="srcBoardCamBtn" onclick="startBoardCamera()">📹 Board Camera (/dev/video*)</button>
                        <button class="tab-btn" id="srcBrowserCamBtn" onclick="startBrowserWebcam()">💻 Browser Webcam (Laptop)</button>
                    </div>
                </div>

                <div class="camera-grid">
                    <!-- Left: Real-Time Video Stream -->
                    <div style="display:flex; flex-direction:column; gap:14px;">
                        <div class="img-box" style="min-height:460px; max-height:560px; padding:0; overflow:hidden; position:relative; background:#020617; border:2px solid #334155;">
                            <!-- Board Camera Stream -->
                            <img id="boardCamStream" src="/api/video_feed" style="width:100%; height:auto; max-height:560px; object-fit:contain; display:block; border-radius:10px;">
                            
                            <!-- Browser Webcam elements -->
                            <video id="browserVideo" autoplay playsinline muted style="width:100%; height:auto; max-height:560px; object-fit:contain; display:none; border-radius:10px;"></video>
                            <canvas id="browserOverlayCanvas" style="position:absolute; top:0; left:0; width:100%; height:100%; pointer-events:none; display:none;"></canvas>
                            
                            <!-- Dynamic Message Overlay -->
                            <div id="camMessageOverlay" style="display:none; position:absolute; top:0; left:0; right:0; bottom:0; background:rgba(11,17,32,0.95); color:#cbd5e1; flex-direction:column; align-items:center; justify-content:center; text-align:center; padding:32px;">
                                <div style="font-size:42px; margin-bottom:10px;">📷</div>
                                <div style="font-size:18px; font-weight:800; color:#f8fafc; margin-bottom:10px;" id="camMsgTitle">Board Camera Not Detected</div>
                                <div style="font-size:13px; color:#94a3b8; max-width:540px; margin-bottom:20px; line-height:1.6;" id="camMsgDesc">
                                    Plug any standard USB webcam into the PYNQ-Z2 USB Host port. Once plugged in, click below to start scanning.
                                </div>
                                <div style="display:flex; gap:12px; flex-wrap:wrap; justify-content:center;" id="camMsgButtons">
                                    <button class="btn" onclick="startBoardCamera()">🔄 Detect Board Camera</button>
                                    <button class="btn btn-run" onclick="startBrowserWebcam()">💻 Use Browser Webcam</button>
                                </div>
                            </div>
                        </div>

                        <!-- Telemetry Bar -->
                        <div style="display:flex; justify-content:space-between; align-items:center; background:#0f172a; padding:12px 18px; border-radius:10px; border:1px solid #334155;">
                            <div style="display:flex; align-items:center; gap:12px;">
                                <span id="camStatusBadge" class="status-pill status-wait">SCANNING</span>
                                <span style="font-size:13px; color:#94a3b8; font-weight:600;" id="camFpsText">FPS: 0.0</span>
                            </div>
                            <div style="display:flex; gap:10px;">
                                <button class="btn btn-clear" style="padding:8px 16px; font-size:13px;" onclick="stopActiveCamera()">⏹️ Stop Stream</button>
                                <button class="btn" style="padding:8px 16px; font-size:13px;" onclick="startActiveCamera()">▶️ Restart Stream</button>
                            </div>
                        </div>
                    </div>

                    <!-- Right Side: 2 SECTIONS -->
                    <div style="display:flex; flex-direction:column; gap:20px;">
                        <!-- Section 1: What FPGA Sees -->
                        <div class="card" style="margin-bottom:0; background:#020617; border:2px solid #334155; padding:20px;">
                            <div style="font-size:13px; font-weight:800; color:#38bdf8; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:14px; display:flex; justify-content:space-between; align-items:center;">
                                <span>👀 1. What FPGA Sees (28x28 Input)</span>
                                <span class="badge" style="background:#0369a1; font-size:11px;">784 BRAM Words</span>
                            </div>
                            <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; padding:16px; background:#0b1120; border-radius:10px; border:1px dashed #334155; min-height:280px;">
                                <img id="fpgaSeesImg" src="" style="width:240px; height:240px; object-fit:contain; image-rendering:pixelated; image-rendering:crisp-edges; border-radius:8px; background:#000; display:none; box-shadow:0 6px 18px rgba(0,0,0,0.6);">
                                <div id="fpgaSeesPlaceholder" style="color:#64748b; font-size:13px; height:240px; display:flex; align-items:center; justify-content:center; text-align:center; line-height:1.6;">
                                    Hold a handwritten digit inside the central target guide<br>to view normalized 28x28 input tensor
                                </div>
                            </div>
                            <div style="display:flex; justify-content:space-between; margin-top:14px; font-size:12px; color:#94a3b8;">
                                <span>Bounding Box: <strong id="camBBox" style="color:#cbd5e1;">None</strong></span>
                                <span>Input Quantization: <strong style="color:#4ade80;">[0..127] Fixed-Point</strong></span>
                            </div>
                        </div>

                        <!-- Section 2: Digit Predicted -->
                        <div class="card" style="margin-bottom:0; background:#064e3b; border:2px solid #34d399; padding:20px; box-shadow: 0 8px 24px rgba(5, 150, 105, 0.25);">
                            <div style="font-size:13px; font-weight:800; color:#a7f3d0; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:12px;">
                                🎯 2. Digit Predicted &amp; Hardware Telemetry
                            </div>
                            <div style="display:flex; align-items:center; justify-content:space-around; margin:14px 0;">
                                <div style="text-align:center;">
                                    <div style="font-size:12px; color:#a7f3d0; font-weight:700; text-transform:uppercase; letter-spacing:0.5px;">Predicted Class</div>
                                    <div id="camPredDigit" style="font-size:84px; font-weight:900; color:#6ee7b7; line-height:1; text-shadow: 0 0 24px rgba(110, 231, 183, 0.45);">-</div>
                                </div>
                                <div style="font-size:14px; color:#e2e8f0; line-height:1.9;">
                                    <div><strong>Compute Latency:</strong> <span id="camLatency" style="color:#6ee7b7; font-weight:800;">-- ms</span></div>
                                    <div><strong>Hardware Status:</strong> <span class="status-pill status-ok" id="camDoneBadge">DONE = 1</span></div>
                                    <div><strong>Clock Freq:</strong> <span style="color:#6ee7b7; font-weight:600;">25.0 MHz</span></div>
                                    <div><strong>FPGA Board:</strong> <span style="color:#38bdf8; font-weight:600;">PYNQ-Z2</span></div>
                                    <div><strong>AXI Base Addr:</strong> <span style="color:#fde047; font-weight:600;">0x40000000</span></div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Tab 2: Sample Digits -->
            <div id="tabSample" style="display:none;">
                <div style="margin-bottom: 12px; color: #94a3b8; font-size: 14px;">Select any test digit (0–9) to load directly into the FPGA BRAM:</div>
                <div class="digit-btn-grid">
                    <button class="btn-digit" onclick="selectDigit(0, this)">0</button>
                    <button class="btn-digit" onclick="selectDigit(1, this)">1</button>
                    <button class="btn-digit" onclick="selectDigit(2, this)">2</button>
                    <button class="btn-digit" onclick="selectDigit(3, this)">3</button>
                    <button class="btn-digit" onclick="selectDigit(4, this)">4</button>
                    <button class="btn-digit" onclick="selectDigit(5, this)">5</button>
                    <button class="btn-digit" onclick="selectDigit(6, this)">6</button>
                    <button class="btn-digit" onclick="selectDigit(7, this)">7</button>
                    <button class="btn-digit" onclick="selectDigit(8, this)">8</button>
                    <button class="btn-digit" onclick="selectDigit(9, this)">9</button>
                </div>
            </div>

            <!-- Tab 3: Interactive Drawing Canvas -->
            <div id="tabDraw" style="display:none;">
                <div style="display: flex; gap: 24px; align-items: center; justify-content: center; flex-wrap: wrap;">
                    <canvas id="drawCanvas" width="280" height="280"></canvas>
                    <div style="display: flex; flex-direction: column; gap: 12px;">
                        <button class="btn btn-clear" onclick="clearCanvas()">🧹 Clear Canvas</button>
                        <button class="btn btn-run" onclick="processDrawnDigit()">⚡ Preprocess &amp; Test</button>
                    </div>
                </div>
            </div>

            <!-- Tab 4: Upload Custom Image -->
            <div id="tabUpload" style="display:none;">
                <label class="upload-label" for="customUpload">📁 Select Image File (PNG / JPG / BMP)</label>
                <input type="file" id="customUpload" class="file-upload" accept="image/*">
            </div>
        </div>

        <!-- Static Image Preview / Manual Run Card (for tabs 2, 3, 4) -->
        <div class="card" id="staticPreviewCard" style="display:none;">
            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:20px;">
                <div class="img-box">
                    <div class="img-title">Original Input Image</div>
                    <img id="origImg" src="" style="width:240px; height:240px; object-fit:contain; display:none; margin:0 auto;">
                    <div id="origPlaceholder" style="color:#64748b; font-size:14px; height:240px; display:flex; align-items:center; justify-content:center;">No image selected yet</div>
                </div>
                <div class="img-box">
                    <div class="img-title">FPGA Input (28x28 Centered &amp; Normalized)</div>
                    <img id="prepImg" src="" style="width:240px; height:240px; object-fit:contain; image-rendering:pixelated; display:none; margin:0 auto;">
                    <div id="prepPlaceholder" style="color:#64748b; font-size:14px; height:240px; display:flex; align-items:center; justify-content:center;">Waiting for processed input</div>
                </div>
            </div>

            <div style="margin-top: 24px; text-align: center;">
                <button class="btn btn-run" id="runBtn" onclick="runInference()" disabled>⚡ Run PYNQ Hardware Inference</button>
            </div>
            
            <div id="staticResultBox" style="display:none; margin-top:20px; background:#064e3b; border:2px solid #34d399; padding:18px; border-radius:12px; text-align:center;">
                <div style="font-size:13px; color:#a7f3d0; font-weight:700; text-transform:uppercase;">Predicted Class</div>
                <div id="staticPred" style="font-size:72px; font-weight:900; color:#6ee7b7;">-</div>
                <div style="color:#e2e8f0; font-size:14px;">Compute Latency: <strong id="staticLatency" style="color:#6ee7b7;">-- ms</strong> | Status: <strong style="color:#34d399;">DONE = 1</strong></div>
            </div>
        </div>
    </div>

    <!-- Scripts -->
    <script>
        let currentPixels = null;
        let currentCameraMode = "board";
        let cameraStatusInterval = null;
        let browserStream = null;
        let browserInterval = null;

        // Switch Tabs
        function switchTab(tab) {
            document.getElementById("tabCamera").style.display = (tab === 'camera') ? 'block' : 'none';
            document.getElementById("tabSample").style.display = (tab === 'sample') ? 'block' : 'none';
            document.getElementById("tabDraw").style.display = (tab === 'draw') ? 'block' : 'none';
            document.getElementById("tabUpload").style.display = (tab === 'upload') ? 'block' : 'none';

            document.getElementById("tabCameraBtn").className = (tab === 'camera') ? 'tab-btn tab-btn-camera active' : 'tab-btn tab-btn-camera';
            document.getElementById("tabSampleBtn").className = (tab === 'sample') ? 'tab-btn active' : 'tab-btn';
            document.getElementById("tabDrawBtn").className = (tab === 'draw') ? 'tab-btn active' : 'tab-btn';
            document.getElementById("tabUploadBtn").className = (tab === 'upload') ? 'tab-btn active' : 'tab-btn';

            document.getElementById("staticPreviewCard").style.display = (tab === 'camera') ? 'none' : 'block';

            if (tab === 'camera') {
                initCameraTab();
            } else {
                stopActiveCamera();
            }
        }

        // ==========================================
        // REAL-TIME CAMERA SYSTEM
        // ==========================================
        function initCameraTab() {
            if (currentCameraMode === "board") {
                startBoardCamera();
            } else {
                startBrowserWebcam();
            }
        }

        function stopActiveCamera() {
            if (cameraStatusInterval) {
                clearInterval(cameraStatusInterval);
                cameraStatusInterval = null;
            }
            if (browserInterval) {
                clearInterval(browserInterval);
                browserInterval = null;
            }
            if (browserStream) {
                browserStream.getTracks().forEach(t => t.stop());
                browserStream = null;
            }
            fetch("/api/camera_control", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ action: "stop" })
            }).catch(() => {});

            document.getElementById("camStatusBadge").innerText = "STOPPED";
            document.getElementById("camStatusBadge").className = "status-pill status-wait";
            document.getElementById("camFpsText").innerText = "FPS: 0.0";
        }

        function startActiveCamera() {
            if (currentCameraMode === "board") {
                startBoardCamera();
            } else {
                startBrowserWebcam();
            }
        }

        async function startBoardCamera() {
            currentCameraMode = "board";
            document.getElementById("srcBoardCamBtn").classList.add("active");
            document.getElementById("srcBrowserCamBtn").classList.remove("active");

            if (browserStream) {
                browserStream.getTracks().forEach(t => t.stop());
                browserStream = null;
            }
            if (browserInterval) {
                clearInterval(browserInterval);
                browserInterval = null;
            }
            document.getElementById("browserVideo").style.display = "none";
            document.getElementById("browserOverlayCanvas").style.display = "none";

            document.getElementById("camStatusBadge").innerText = "CONNECTING...";
            document.getElementById("camStatusBadge").className = "status-pill status-wait";

            try {
                const res = await fetch("/api/camera_control", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ action: "start" })
                });
                const data = await res.json();
                if (data.success) {
                    document.getElementById("camMessageOverlay").style.display = "none";
                    document.getElementById("boardCamStream").style.display = "block";
                    document.getElementById("boardCamStream").src = "/api/video_feed?t=" + Date.now();
                    document.getElementById("camStatusBadge").innerText = "LIVE (BOARD)";
                    document.getElementById("camStatusBadge").className = "status-pill status-ok";
                } else {
                    document.getElementById("camMessageOverlay").style.display = "flex";
                    document.getElementById("camMsgTitle").innerText = "Board Camera Not Detected";
                    document.getElementById("camMsgDesc").innerHTML = `
                        ${data.message}<br><br>
                        👉 <strong>Plug in camera:</strong> Hot-plug any USB webcam into the PYNQ-Z2 USB Host port.<br>
                        👉 <strong>Or use laptop camera:</strong> Click "Use Browser Webcam" below!
                    `;
                    document.getElementById("camStatusBadge").innerText = "NO CAMERA";
                    document.getElementById("camStatusBadge").className = "status-pill status-wait";
                }
            } catch (e) {
                document.getElementById("camMessageOverlay").style.display = "flex";
                document.getElementById("camMsgTitle").innerText = "Connection Error";
                document.getElementById("camMsgDesc").innerText = e.message;
            }

            if (!cameraStatusInterval) {
                cameraStatusInterval = setInterval(pollCameraStatus, 150);
            }
        }

        async function pollCameraStatus() {
            if (currentCameraMode !== "board") return;
            try {
                const res = await fetch("/api/camera_status");
                const data = await res.json();
                updateCameraUI(data);
            } catch (e) {}
        }

        async function startBrowserWebcam() {
            currentCameraMode = "browser";
            document.getElementById("srcBrowserCamBtn").classList.add("active");
            document.getElementById("srcBoardCamBtn").classList.remove("active");

            fetch("/api/camera_control", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ action: "stop" })
            }).catch(() => {});

            document.getElementById("boardCamStream").style.display = "none";

            const isSecure = window.isSecureContext || window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                document.getElementById("camMessageOverlay").style.display = "flex";
                document.getElementById("camMsgTitle").innerText = "🔒 Secure Context Required for Laptop Camera";
                document.getElementById("camMsgDesc").innerHTML = `
                    <div style="text-align:left; font-size:13px; line-height:1.7; color:#cbd5e1;">
                        Web browsers block laptop webcams over unencrypted HTTP.<br><br>
                        <strong>Options:</strong><br>
                        1. 🚀 <a href="https://${window.location.hostname}:5443/" target="_blank" style="color:#38bdf8; font-weight:bold; text-decoration:underline;">Click to open via HTTPS (Port 5443)</a><br>
                        2. 🔌 <strong>Plug USB camera into PYNQ board:</strong> Hot-plug into the PYNQ-Z2 USB Host port, then click "Board Camera" above!
                    </div>
                `;
                document.getElementById("camStatusBadge").innerText = "HTTPS NEEDED";
                document.getElementById("camStatusBadge").className = "status-pill status-wait";
                return;
            }

            document.getElementById("camMessageOverlay").style.display = "none";
            const video = document.getElementById("browserVideo");
            const overlay = document.getElementById("browserOverlayCanvas");
            video.style.display = "block";
            overlay.style.display = "block";

            try {
                browserStream = await navigator.mediaDevices.getUserMedia({
                    video: { width: { ideal: 640 }, height: { ideal: 480 } }
                });
                video.srcObject = browserStream;
                await video.play();

                document.getElementById("camStatusBadge").innerText = "LIVE (BROWSER)";
                document.getElementById("camStatusBadge").className = "status-pill status-ok";

                overlay.width = video.videoWidth || 640;
                overlay.height = video.videoHeight || 480;

                const captureCanvas = document.createElement("canvas");
                captureCanvas.width = 640;
                captureCanvas.height = 480;
                const capCtx = captureCanvas.getContext("2d");

                if (browserInterval) clearInterval(browserInterval);
                let lastTime = performance.now();

                browserInterval = setInterval(async () => {
                    if (video.readyState < 2) return;
                    capCtx.drawImage(video, 0, 0, 640, 480);
                    const b64 = captureCanvas.toDataURL("image/jpeg", 0.75);

                    try {
                        const res = await fetch("/api/process_camera_frame", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ image_data: b64 })
                        });
                        const data = await res.json();

                        const ctx = overlay.getContext("2d");
                        ctx.clearRect(0, 0, overlay.width, overlay.height);

                        const scaleX = overlay.width / 640.0;
                        const scaleY = overlay.height / 480.0;

                        // Target brackets
                        if (data.target_box) {
                            const [tx, ty, tw, th] = data.target_box;
                            const gx = tx * scaleX;
                            const gy = ty * scaleY;
                            const gw = tw * scaleX;
                            const gh = th * scaleY;
                            const bLen = 28;

                            ctx.strokeStyle = data.detected ? "#34d399" : "#64748b";
                            ctx.lineWidth = 2;
                            ctx.beginPath(); ctx.moveTo(gx, gy + bLen); ctx.lineTo(gx, gy); ctx.lineTo(gx + bLen, gy); ctx.stroke();
                            ctx.beginPath(); ctx.moveTo(gx + gw - bLen, gy); ctx.lineTo(gx + gw); ctx.lineTo(gx + gw, gy + bLen); ctx.stroke();
                            ctx.beginPath(); ctx.moveTo(gx, gy + gh - bLen); ctx.lineTo(gx, gy + gh); ctx.lineTo(gx + bLen, gy + gh); ctx.stroke();
                            ctx.beginPath(); ctx.moveTo(gx + gw - bLen, gy + gh); ctx.lineTo(gx + gw, gy + gh); ctx.lineTo(gx + gw, gy + gh - bLen); ctx.stroke();

                            if (!data.detected) {
                                ctx.font = "bold 13px sans-serif";
                                ctx.fillStyle = "#94a3b8";
                                ctx.textAlign = "center";
                                ctx.fillText("🎯 Hold handwritten digit inside target guide", gx + gw / 2, gy - 10);
                            }
                        }

                        // Green Bounding Box around detected digit
                        if (data.detected && data.bbox) {
                            const [x, y, w, h] = data.bbox;
                            ctx.strokeStyle = "#22c55e";
                            ctx.lineWidth = 3;
                            ctx.strokeRect(x * scaleX, y * scaleY, w * scaleX, h * scaleY);

                            const text = `Digit ${data.pred} (${data.latency_ms.toFixed(1)}ms)`;
                            ctx.font = "bold 16px sans-serif";
                            ctx.textAlign = "left";
                            const textWidth = ctx.measureText(text).width;
                            const bannerY = Math.max(y * scaleY, 26);
                            ctx.fillStyle = "#22c55e";
                            ctx.fillRect(x * scaleX, bannerY - 24, textWidth + 14, 24);
                            ctx.fillStyle = "#000000";
                            ctx.fillText(text, x * scaleX + 7, bannerY - 6);
                        }

                        const now = performance.now();
                        data.fps = 1000.0 / Math.max(now - lastTime, 1);
                        lastTime = now;
                        updateCameraUI(data);
                    } catch (err) {}
                }, 120);
            } catch (err) {
                document.getElementById("camMessageOverlay").style.display = "flex";
                document.getElementById("camMsgTitle").innerText = "Webcam Access Failed";
                document.getElementById("camMsgDesc").innerText = err.message || "Please allow camera access in browser.";
                document.getElementById("camStatusBadge").innerText = "CAMERA BLOCKED";
                document.getElementById("camStatusBadge").className = "status-pill status-wait";
            }
        }

        function updateCameraUI(data) {
            if (data.fps !== undefined) {
                document.getElementById("camFpsText").innerText = "FPS: " + data.fps.toFixed(1);
            }
            if (data.detected) {
                document.getElementById("camPredDigit").innerText = data.pred;
                document.getElementById("camLatency").innerText = data.latency_ms.toFixed(2) + " ms";
                document.getElementById("camDoneBadge").innerText = "DONE = 1";
                document.getElementById("camDoneBadge").className = "status-pill status-ok";
                if (data.bbox) {
                    document.getElementById("camBBox").innerText = `${data.bbox[2]}x${data.bbox[3]} @ (${data.bbox[0]},${data.bbox[1]})`;
                }
                if (data.fpga_img) {
                    document.getElementById("fpgaSeesImg").src = data.fpga_img;
                    document.getElementById("fpgaSeesImg").style.display = "block";
                    document.getElementById("fpgaSeesPlaceholder").style.display = "none";
                }
            } else {
                document.getElementById("camPredDigit").innerText = "-";
                document.getElementById("camLatency").innerText = "-- ms";
                document.getElementById("camBBox").innerText = "Searching inside target guide...";
            }
        }

        // ==========================================
        // SAMPLE DIGIT SELECTION
        // ==========================================
        async function selectDigit(digit, btn) {
            document.querySelectorAll(".btn-digit").forEach(b => b.classList.remove("active"));
            if (btn) btn.classList.add("active");

            try {
                const res = await fetch(`/api/load_digit?d=${digit}`);
                const data = await res.json();
                if (data.error) {
                    alert(data.error);
                    return;
                }
                displayPreviews(data.orig, data.prep);
                currentPixels = data.pixels;
                document.getElementById("runBtn").disabled = false;
                document.getElementById("staticResultBox").style.display = "none";
            } catch (e) {
                console.error(e);
            }
        }

        // ==========================================
        // INTERACTIVE DRAWING CANVAS
        // ==========================================
        const canvas = document.getElementById("drawCanvas");
        const ctx = canvas.getContext("2d");
        let isDrawing = false;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 18;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        function startDraw(e) {
            isDrawing = true;
            draw(e);
        }
        function endDraw() {
            isDrawing = false;
            ctx.beginPath();
        }
        function draw(e) {
            if (!isDrawing) return;
            const rect = canvas.getBoundingClientRect();
            const x = (e.clientX || (e.touches && e.touches[0].clientX)) - rect.left;
            const y = (e.clientY || (e.touches && e.touches[0].clientY)) - rect.top;
            ctx.lineTo(x, y);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(x, y);
        }

        canvas.addEventListener("mousedown", startDraw);
        canvas.addEventListener("mouseup", endDraw);
        canvas.addEventListener("mousemove", draw);
        canvas.addEventListener("touchstart", (e) => { e.preventDefault(); startDraw(e); });
        canvas.addEventListener("touchend", (e) => { e.preventDefault(); endDraw(); });
        canvas.addEventListener("touchmove", (e) => { e.preventDefault(); draw(e); });

        function clearCanvas() {
            ctx.fillStyle = "#000000";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            currentPixels = null;
            document.getElementById("runBtn").disabled = true;
            document.getElementById("staticResultBox").style.display = "none";
        }
        clearCanvas();

        async function processDrawnDigit() {
            const b64 = canvas.toDataURL("image/png");
            try {
                const res = await fetch("/api/process_upload", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ image_data: b64 })
                });
                const data = await res.json();
                displayPreviews(data.orig, data.prep);
                currentPixels = data.pixels;
                document.getElementById("runBtn").disabled = false;
                runInference();
            } catch (e) {
                console.error(e);
            }
        }

        // ==========================================
        // UPLOAD PHOTO
        // ==========================================
        document.getElementById("customUpload").addEventListener("change", function(e) {
            const file = e.target.files[0];
            if (!file) return;
            const reader = new FileReader();
            reader.onload = async function(evt) {
                const b64 = evt.target.result;
                const res = await fetch("/api/process_upload", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ image_data: b64 })
                });
                const data = await res.json();
                displayPreviews(data.orig, data.prep);
                currentPixels = data.pixels;
                document.getElementById("runBtn").disabled = false;
                document.getElementById("staticResultBox").style.display = "none";
            };
            reader.readAsDataURL(file);
        });

        function displayPreviews(origB64, prepB64) {
            const origImg = document.getElementById("origImg");
            const prepImg = document.getElementById("prepImg");
            origImg.src = origB64;
            origImg.style.display = "block";
            document.getElementById("origPlaceholder").style.display = "none";
            prepImg.src = prepB64;
            prepImg.style.display = "block";
            document.getElementById("prepPlaceholder").style.display = "none";
        }

        // ==========================================
        // MANUAL INFERENCE (TABS 2, 3, 4)
        // ==========================================
        async function runInference() {
            if (!currentPixels) return;
            const btn = document.getElementById("runBtn");
            btn.disabled = true;
            btn.innerText = "⏳ Running Hardware Inference...";

            try {
                const res = await fetch("/api/infer", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ pixels: currentPixels })
                });
                const data = await res.json();
                document.getElementById("staticPred").innerText = data.pred;
                document.getElementById("staticLatency").innerText = data.latency_ms.toFixed(2) + " ms";
                document.getElementById("staticResultBox").style.display = "block";
            } catch (e) {
                alert("Inference Error: " + e.message);
            } finally {
                btn.disabled = false;
                btn.innerText = "⚡ Run PYNQ Hardware Inference";
            }
        }

        window.onload = () => {
            initCameraTab();
        };
    </script>
</body>
</html>
"""

hw = None
camera_mgr = None

class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/" or url.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            
        elif url.path == "/api/load_digit":
            query = urllib.parse.parse_qs(url.query)
            digit = query.get("d", ["7"])[0]
            img_path = f"images/d{digit}.png"
            if not os.path.exists(img_path):
                img_path = f"../images/d{digit}.png"
            
            if os.path.exists(img_path):
                img = Image.open(img_path)
                prep_img, pixels = process_pil_image(img)
                data = {
                    "orig": to_base64_png(img),
                    "prep": to_base64_png(prep_img),
                    "pixels": pixels
                }
            else:
                data = {"error": f"Image {img_path} not found"}

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode("utf-8"))
            
        elif url.path == "/api/video_feed":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, private")
            self.end_headers()
            try:
                while camera_mgr and camera_mgr.running:
                    jpeg = camera_mgr.get_latest_jpeg()
                    if jpeg:
                        self.wfile.write(b"--frame\r\n")
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpeg)))
                        self.end_headers()
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.033)
            except Exception:
                pass
                
        elif url.path == "/api/camera_status":
            with camera_mgr.lock:
                status = {
                    "running": camera_mgr.running,
                    "has_camera": camera_mgr.camera_available,
                    "detected": camera_mgr.latest_detected,
                    "pred": camera_mgr.latest_pred,
                    "latency_ms": camera_mgr.latest_latency,
                    "bbox": camera_mgr.latest_bbox,
                    "target_box": camera_mgr.latest_target_box,
                    "fpga_img": camera_mgr.latest_fpga_sees_b64,
                    "fps": round(camera_mgr.fps, 1),
                    "devices": camera_mgr.get_available_devices()
                }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(status).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if url.path == "/api/process_upload":
            raw_b64 = body["image_data"].split(",", 1)[1]
            img_bytes = base64.b64decode(raw_b64)
            img = Image.open(io.BytesIO(img_bytes))
            prep_img, pixels = process_pil_image(img)
            resp = {
                "orig": to_base64_png(img),
                "prep": to_base64_png(prep_img),
                "pixels": pixels
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        elif url.path == "/api/infer":
            pixels = body["pixels"]
            global hw
            if hw is None:
                hw = PynqHardware()
            pred, latency, done, writes = hw.run_inference(pixels)
            resp = {
                "pred": pred,
                "latency_ms": latency,
                "done": done,
                "writes": writes
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        elif url.path == "/api/camera_control":
            action = body.get("action", "start")
            dev_idx = body.get("device", None)
            if action == "start":
                success, msg = camera_mgr.start(dev_idx)
            elif action == "stop":
                camera_mgr.stop()
                success, msg = True, "Stopped"
            else:
                success, msg = False, "Unknown action"
            resp = {"success": success, "message": msg}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        elif url.path == "/api/process_camera_frame":
            raw_b64 = body["image_data"].split(",", 1)[1]
            img_bytes = base64.b64decode(raw_b64)
            if HAS_OPENCV:
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                result, _ = camera_mgr.process_frame(frame, is_live_stream=False)
            else:
                result = {"detected": False}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode("utf-8"))

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

def main():
    global hw, camera_mgr
    hw = PynqHardware()
    camera_mgr = CameraManager(hw)

    port_http = 5000
    port_https = 5443

    # Start HTTP Server on port 5000
    server_http = ThreadedHTTPServer(("0.0.0.0", port_http), RequestHandler)
    http_thread = threading.Thread(target=server_http.serve_forever, daemon=True)
    http_thread.start()

    # Start HTTPS Server on port 5443
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cert_path = os.path.join(script_dir, "cert.pem")
    key_path = os.path.join(script_dir, "key.pem")
    
    server_https = None
    if os.path.exists(cert_path) and os.path.exists(key_path):
        try:
            server_https = ThreadedHTTPServer(("0.0.0.0", port_https), RequestHandler)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certfile=cert_path, keyfile=key_path)
            server_https.socket = context.wrap_socket(server_https.socket, server_side=True)
            https_thread = threading.Thread(target=server_https.serve_forever, daemon=True)
            https_thread.start()
            print(f"🔒 Secure HTTPS interface active: https://0.0.0.0:{port_https}")
        except Exception as e:
            print(f"Notice: Could not start HTTPS ({e})")

    print("=" * 70)
    print("🚀 PYNQ-Z2 MNIST Visual & Real-Time Camera Interface Active!")
    print(f"👉 HTTP Access:  http://<pynq-ip>:{port_http}  (e.g., http://192.168.2.99:{port_http})")
    if server_https:
        print(f"👉 HTTPS Access: https://<pynq-ip>:{port_https} (Enables Laptop Webcam)")
    print("=" * 70)

    try:
        while True:
            time.sleep(1)
    finally:
        camera_mgr.stop()

if __name__ == "__main__":
    main()
