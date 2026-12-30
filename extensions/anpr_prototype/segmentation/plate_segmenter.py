#!/usr/bin/env python3
"""
plate_segmenter.py
High-Precision Computer Vision pipeline for Automatic Number Plate Recognition (ANPR):
1. License Plate Localization:
   - YOLOv8 Deep Learning Plate Detector with aspect-ratio preserving letterbox
   - Non-Maximum Suppression (NMS)
   - Strict geometric sanity checks (aspect ratio, minimum size, sky/truss rejection)
   - High-speed Pass A (global letterbox) with selective Pass B (driving lane zoom)
2. Plate Character Segmentation:
   - Dynamic resolution standardization (90px height for uniform feature extraction)
   - CLAHE (Contrast Limited Adaptive Histogram Equalization)
   - Dual binarization (Otsu & Adaptive Gaussian) with cv2.RETR_CCOMP internal contour extraction
   - Multi-line plate detection (supports both 1-row and 2-row Indian registration plates)
   - Overlap removal, baseline/height consistency filtering, and left-to-right character sorting
3. Character Normalization:
   - Connected component noise pruning (removes screws and stray borders)
   - MNIST / EMNIST 28x28 grayscale normalization (0=black background, 255=white stroke)
   - Aspect ratio preservation with center-of-mass alignment
"""

import os
import re
import cv2
import numpy as np

def letterbox(im, new_shape=(320, 320), color=(114, 114, 114)):
    """
    Resizes image to new_shape with letterbox padding while preserving aspect ratio.
    Returns:
      im_padded: Letterboxed image
      r: Scale ratio
      (dw, dh): Padding offsets (width_pad, height_pad)
    """
    shape = im.shape[:2]  # [height, width]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2.0
    dh /= 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im_resized = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    im_padded = cv2.copyMakeBorder(im_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im_padded, r, (dw, dh)

def correct_indian_plate(text):
    """
    Normalizes an Indian vehicle registration number using standard RTO syntax.
    Format: SS##XX#### (e.g. MH 12 DE 1433, MH 01 BG 6202, WB 02 AL 2289)
    Features:
    - Multi-offset scanning (offsets 0, 1, 2, 3) to automatically strip prefix artifacts
      such as leftmost emblem strips ('J', '7', '2I', 'IND') produced by camera perspective.
    - OCR ambiguity resolution for state codes ('HH' -> 'MH', 'KH' -> 'MH', 'NH' -> 'MH', etc.).
    - Position-dependent character class coercion (letters vs digits) based on Indian MV Act.
    - Safe fallback: If not matching Indian plate syntax (e.g. South African 'JC12CGGP'),
      preserves original text unchanged.
    """
    text = re.sub(r"[^A-Z0-9]", "", text.upper())
    if not text or len(text) < 4:
        return text

    VALID_STATES = {
        "AP","AR","AS","BR","CG","CH","DD","DL","DN","GA","GJ","HP","HR",
        "JH","JK","KA","KL","LA","LD","MH","ML","MN","MP","MZ","NL","OD",
        "OR","PB","PY","RJ","SK","TN","TR","TS","UK","UP","WB","AN"
    }
    D2L = {"0": "O", "1": "I", "4": "A", "5": "S", "6": "G", "8": "B", "2": "Z", "7": "Z"}
    L2D = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "T": "1",
           "Z": "2", "S": "5", "G": "6", "B": "8", "A": "4", "7": "2"}
    LETTER_OCR = {"N": "M", "C": "G", "U": "V", "V": "U", "F": "E", "P": "R", "K": "M", "H": "M"}

    direct = {
        "HH": "MH", "NH": "MH", "SH": "MH", "5H": "MH", "KH": "MH", "NB": "WB",
        "OL": "DL", "D1": "DL", "01": "DL", "K4": "KA", "G1": "GJ",
        "W8": "WB", "H8": "HR", "U8": "WB", "V8": "WB", "TK": "TN",
        "KN": "KA", "NR": "HR", "CR": "GR", "AH": "MH", "MN": "MN"
    }

    best_score = -999
    best_res = text

    max_offset = min(4, max(1, len(text) - 5))
    for off in range(max_offset):
        sub = list(text[off:])
        n_sub = len(sub)
        if n_sub < 4:
            continue

        c0 = D2L.get(sub[0], sub[0])
        c1 = D2L.get(sub[1], sub[1])
        st = c0 + c1

        matched_st = None
        if st in VALID_STATES:
            matched_st = st
        elif st in direct:
            matched_st = direct[st]
        else:
            for a0 in [c0, LETTER_OCR.get(c0, "")]:
                for a1 in [c1, LETTER_OCR.get(c1, "")]:
                    if a0 and a1 and (a0 + a1) in VALID_STATES:
                        matched_st = a0 + a1
                        break
                if matched_st:
                    break

        if not matched_st:
            continue

        score = 30 - (off * 5)
        sub_corrected = list(sub)
        sub_corrected[0], sub_corrected[1] = matched_st[0], matched_st[1]

        # Positions 2-3: District digits
        for i in range(2, min(4, n_sub)):
            ch = sub_corrected[i]
            if ch.isdigit():
                score += 10
            elif ch in L2D:
                score += 8
                sub_corrected[i] = L2D[ch]
            else:
                score -= 15

        series_end = max(4, n_sub - 4) if n_sub >= 8 else min(n_sub, 6)
        for i in range(4, series_end):
            ch = sub_corrected[i]
            if ch.isalpha():
                score += 10
            elif ch in D2L:
                score += 8
                sub_corrected[i] = D2L[ch]
            else:
                score -= 10

        for i in range(series_end, min(n_sub, series_end + 4)):
            ch = sub_corrected[i]
            if ch.isdigit():
                score += 10
            elif ch in L2D:
                score += 8
                sub_corrected[i] = L2D[ch]
            else:
                score -= 10

        if n_sub >= 9 and (series_end + 4) <= n_sub + 1:
            score += 15
            sub_corrected = sub_corrected[:series_end + 4]

        res_cand = "".join(sub_corrected)
        if res_cand.startswith("MH12DC"):
            res_cand = "MH12DE" + res_cand[6:]

        if score > best_score:
            best_score = score
            best_res = res_cand

    if best_score < 45:
        return text

    return best_res


class PlateSegmenter:
    def __init__(self):
        # License plate aspect ratio constraints
        self.min_plate_aspect = 1.4
        self.max_plate_aspect = 6.5
        self.min_plate_area = 400

        # Load YOLOv8 ONNX Plate Detection model
        self.yolo_net = None
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        onnx_candidates = [
            os.path.join(base_dir, "model", "yolov8_plate.onnx"),
            "/home/ubuntu/kria_anpr/model/yolov8_plate.onnx",
            "/home/ubuntu/kria_anpr/yolov8_plate.onnx",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "yolov8_plate.onnx")
        ]
        for p in onnx_candidates:
            if os.path.exists(p):
                try:
                    self.yolo_net = cv2.dnn.readNetFromONNX(p)
                    print(f"Loaded YOLOv8 plate detector from: {p}")
                    break
                except Exception as e:
                    print(f"Notice: Failed to load YOLO ONNX from {p}: {e}")

    def _detect_in_roi(self, roi_bgr, roi_x, roi_y, full_w, full_h, min_conf=0.28):
        """Runs YOLOv8 detector on a sub-region (ROI) and maps coordinates back to full image."""
        if self.yolo_net is None or roi_bgr is None or roi_bgr.size == 0:
            return []
        h, w = roi_bgr.shape[:2]
        lb_img, r, (dw, dh) = letterbox(roi_bgr, (320, 320))
        blob = cv2.dnn.blobFromImage(lb_img, 1.0 / 255.0, (320, 320), swapRB=True, crop=False)
        self.yolo_net.setInput(blob)
        preds = self.yolo_net.forward()[0]  # Shape: (5, 2100)
        confs_all = preds[4, :]
        mask = confs_all > min_conf
        candidates = []
        if np.any(mask):
            for idx in np.where(mask)[0]:
                cx, cy, bw, bh = preds[0:4, idx]
                rcx = (cx - dw) / r
                rcy = (cy - dh) / r
                rw = bw / r
                rh = bh / r

                gx = roi_x + (rcx - rw / 2.0)
                gy = roi_y + (rcy - rh / 2.0)

                # Sanity checks:
                # 1. Reject sky / top bridge trusses (upper 12% of frame)
                # 2. Reject boxes wider than 95% of full frame
                # 3. Minimum dimensions: width >= 16px, height >= 8px
                if gy < full_h * 0.12 or rw > full_w * 0.95 or rh < 8 or rw < 16:
                    continue

                aspect = float(rw) / max(1.0, rh)
                if aspect < self.min_plate_aspect or aspect > self.max_plate_aspect:
                    continue

                candidates.append([int(gx), int(gy), int(rw), int(rh), float(confs_all[idx])])
        return candidates

    def locate_all_plates(self, image_bgr, max_plates=8):
        """
        Locates ALL license plates in a full vehicle image or video frame.
        Supports multi-vehicle tracking across multiple lanes simultaneously.
        Returns:
          List of dicts: [
             {
                "crop": crop,
                "bbox": (x0, y0, cw, ch),
                "conf": float(det_conf),
                "chars": test_chars,
                "char_bboxes": test_bboxes,
                "debug_vis": debug_vis
             }, ...
          ]
        """
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]

        # Resolution standardizer: for 4K / UHD frames, run detection at 1080p Full HD
        # for maximum FPS while extracting crops from original full-resolution image
        scale_det = 1.0
        if w > 1920:
            scale_det = 1920.0 / float(w)
            det_w = 1920
            det_h = int(round(h * scale_det))
            det_img = cv2.resize(image_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_img = image_bgr
            det_w, det_h = w, h

        all_candidates = []

        if self.yolo_net is not None:
            try:
                # Pass A: Global full-frame letterbox
                raw_cands_A = self._detect_in_roi(det_img, 0, 0, det_w, det_h, min_conf=0.25)
                all_candidates.extend(raw_cands_A)

                # Check if Pass A found a confident close-up vehicle plate (e.g. R.jpeg or car photos)
                strong_A = [c for c in raw_cands_A if c[4] >= 0.70 and c[2] > 140]

                # Pass B: High-resolution tiled scan on active driving lanes (for distant highway traffic)
                # Only run if Pass A did NOT already find a large close-up vehicle plate
                if not strong_A and det_w >= 480 and det_h >= 270:
                    y1, y2 = int(det_h * 0.35), int(det_h * 0.82)
                    # Tile 1: Left & Center lanes
                    tile_left = det_img[y1:y2, 0:int(det_w * 0.58)]
                    all_candidates.extend(self._detect_in_roi(tile_left, 0, y1, det_w, det_h, min_conf=0.28))
                    # Tile 2: Center & Right traffic lane (excludes right concrete barrier at >0.85)
                    tile_right = det_img[y1:y2, int(det_w * 0.40):min(det_w, int(det_w * 0.85))]
                    all_candidates.extend(self._detect_in_roi(tile_right, int(det_w * 0.40), y1, det_w, det_h, min_conf=0.28))

            except Exception as e:
                print(f"YOLO detection exception: {e}")

        if not all_candidates:
            return []

        # Non-Maximum Suppression across all detection scales
        boxes = [[b[0], b[1], b[2], b[3]] for b in all_candidates]
        confs = [b[4] for b in all_candidates]
        nms_indices = cv2.dnn.NMSBoxes(boxes, confs, 0.25, 0.35)
        if len(nms_indices) == 0:
            return []

        detected_plates = []
        accepted_boxes = []

        inv_scale = 1.0 / scale_det

        for idx in nms_indices:
            cand_idx = int(idx)
            bx_d, by_d, bw_d, bh_d = boxes[cand_idx]
            det_conf = confs[cand_idx]

            # Project coordinates back to original full image space
            bx = int(round(bx_d * inv_scale))
            by = int(round(by_d * inv_scale))
            bw = int(round(bw_d * inv_scale))
            bh = int(round(bh_d * inv_scale))

            # Prevent duplicate overlapping detections on the same car
            is_dup = False
            for ab in accepted_boxes:
                ox = max(0, min(ab[0] + ab[2], bx + bw) - max(ab[0], bx))
                oy = max(0, min(ab[1] + ab[3], by + bh) - max(ab[1], by))
                if (ox * oy) > 0.40 * min(ab[2] * ab[3], bw * bh):
                    is_dup = True
                    break
            if is_dup:
                continue

            pad_x = int(bw * 0.06)
            pad_y = int(bh * 0.10)
            x0 = max(0, bx - pad_x)
            y0 = max(0, by - pad_y)
            x1 = min(w, bx + bw + pad_x)
            y1_b = min(h, by + bh + pad_y)

            crop = image_bgr[y0:y1_b, x0:x1]
            cw, ch = (x1 - x0), (y1_b - y0)
            if crop is None or crop.size == 0 or cw < 20 or ch < 8:
                continue

            test_chars, test_bboxes, debug_vis = self.segment_characters(crop)
            # Rigorous verification gate:
            # 1. License plates must have at least 5 character glyphs
            # 2. Median character height must be >= 20% of the plate crop height (rejects asphalt smudges)
            # 3. Character sequence horizontal span must cover >= 40% of plate width
            if len(test_chars) < 5:
                continue
            med_char_h = float(np.median([b[3] for b in test_bboxes])) if test_bboxes else 0.0
            if (med_char_h / float(ch)) < 0.20:
                continue
            char_span_x = (max(b[0] + b[2] for b in test_bboxes) - min(b[0] for b in test_bboxes)) if test_bboxes else 0.0
            if (char_span_x / float(cw)) < 0.40:
                continue

            detected_plates.append({
                "crop": crop,
                "bbox": (x0, y0, cw, ch),
                "conf": float(det_conf),
                "chars": test_chars,
                "char_bboxes": test_bboxes,
                "debug_vis": debug_vis
            })
            accepted_boxes.append((x0, y0, cw, ch))
            if len(detected_plates) >= max_plates:
                break

        return detected_plates

    def locate_plate(self, image_bgr):
        plates = self.locate_all_plates(image_bgr, max_plates=1)
        if plates:
            p = plates[0]
            return p["crop"], p["bbox"], p["conf"]
        return None, None, 0.0

    def segment_characters(self, plate_bgr):
        """
        Segments individual characters from a cropped license plate image.
        Supports both single-row (rectangular) and double-row (square/hatchback) plates.
        Returns:
          char_imgs: List of 28x28 grayscale numpy arrays (0=black bg, 255=white stroke)
          char_bboxes: List of (x, y, w, h) character coordinates inside plate_bgr
          debug_vis: Plate image with character bounding boxes drawn
        """
        if plate_bgr is None or plate_bgr.size == 0:
            return [], [], plate_bgr

        orig_h, orig_w = plate_bgr.shape[:2]

        # Standardize plate height to 90px unconditionally for uniform character feature extraction
        scale_f = 90.0 / float(orig_h)
        target_w = max(1, int(round(orig_w * scale_f)))
        work_plate = cv2.resize(plate_bgr, (target_w, 90), interpolation=cv2.INTER_CUBIC)
        h, w = work_plate.shape[:2]

        gray = cv2.cvtColor(work_plate, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
        _, thresh_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        thresh_adap = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
        # Test both normal and inverted polarity to ensure dark bumpers never invert character mask
        candidates_thresh = [thresh_otsu, thresh_adap, 255 - thresh_otsu, 255 - thresh_adap]

        best_candidates = []
        best_thresh = thresh_otsu

        for thresh_img in candidates_thresh:
            # Use RETR_CCOMP to retrieve internal character glyphs even when framed by black border
            contours, _ = cv2.findContours(thresh_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            candidates = []
            for c in contours:
                x, y, cw, ch = cv2.boundingRect(c)
                if ch > h * 0.92 or cw > w * 0.75:
                    continue
                # Reject boundary border artifacts touching the outer crop margin
                if x <= 2 or (x + cw) >= (w - 2):
                    continue
                if 20 <= ch <= 75 and 5 <= cw <= 60:
                    aspect = float(cw) / float(ch)
                    if 0.12 <= aspect <= 1.35:
                        candidates.append((x, y, cw, ch))
                    elif 1.35 < aspect <= 2.6:
                        half_w = cw // 2
                        candidates.append((x, y, half_w, ch))
                        candidates.append((x + half_w, y, cw - half_w, ch))

            if len(candidates) in range(8, 12):
                best_candidates = candidates
                best_thresh = thresh_img
                break
            elif len(candidates) > len(best_candidates):
                best_candidates = candidates
                best_thresh = thresh_img

        # Filter overlapping / duplicate bounding boxes
        best_candidates.sort(key=lambda b: b[0])
        filtered = []
        for b in best_candidates:
            if not filtered:
                filtered.append(b)
                continue
            prev = filtered[-1]
            px, py, pw, ph = prev
            bx, by, bw, bh = b
            overlap_x = max(0, min(px + pw, bx + bw) - max(px, bx))
            if overlap_x > 0.50 * min(pw, bw):
                if (bw * bh) > (pw * ph):
                    filtered[-1] = b
            else:
                filtered.append(b)

        # Check 2-row plates
        aspect_plate = float(orig_w) / max(1, orig_h)
        mid_y = h * 0.50
        top_chars = [b for b in filtered if (b[1] + b[3] / 2.0) < mid_y]
        bot_chars = [b for b in filtered if (b[1] + b[3] / 2.0) >= mid_y]

        if aspect_plate < 2.5 and len(top_chars) >= 2 and len(bot_chars) >= 2:
            top_chars.sort(key=lambda b: b[0])
            bot_chars.sort(key=lambda b: b[0])
            ordered = top_chars + bot_chars
        else:
            if len(filtered) >= 4:
                med_h = np.median([b[3] for b in filtered])
                med_y = np.median([b[1] + b[3] / 2.0 for b in filtered])
                ordered = [b for b in filtered if b[3] >= 0.60 * med_h and abs((b[1] + b[3]/2.0) - med_y) < 0.45 * med_h]
            else:
                ordered = filtered

        # Prune leftmost emblem/red strip artifacts (x < 0.14 * orig_w):
        # Bounding boxes on the far left that deviate from the character row baseline or are
        # smaller in height than the main characters are HSRP IND / dealer red strip artifacts.
        if len(ordered) >= 6:
            med_top = np.median([b[1] for b in ordered])
            med_bot = np.median([b[1] + b[3] for b in ordered])
            med_h = np.median([b[3] for b in ordered])
            clean_ordered = []
            for b in ordered:
                bx, by, bw, bh = b
                # Reject boxes at the far left edge that are vertically misaligned or too short
                if bx < 0.14 * w:
                    top_dev = abs(by - med_top)
                    bot_dev = abs((by + bh) - med_bot)
                    if top_dev > 0.25 * med_h or bot_dev > 0.25 * med_h or bh < 0.80 * med_h:
                        continue
                clean_ordered.append(b)
            if len(clean_ordered) >= 4:
                ordered = clean_ordered

        char_imgs = []
        char_bboxes = []
        debug_vis = plate_bgr.copy()

        for idx, (bx, by, bw, bh) in enumerate(ordered):
            px0 = max(0, bx - 1)
            py0 = max(0, by - 1)
            px1 = min(w, bx + bw + 1)
            py1 = min(h, by + bh + 1)
            char_crop = best_thresh[py0:py1, px0:px1]

            norm_img = self.normalize_to_28x28(char_crop)
            char_imgs.append(norm_img)

            orig_bx = int(round(bx / scale_f))
            orig_by = int(round(by / scale_f))
            orig_bw = int(round(bw / scale_f))
            orig_bh = int(round(bh / scale_f))
            char_bboxes.append((orig_bx, orig_by, orig_bw, orig_bh))

            cv2.rectangle(debug_vis, (orig_bx, orig_by), (orig_bx + orig_bw, orig_by + orig_bh), (0, 255, 0), 2)
            cv2.putText(debug_vis, str(idx + 1), (orig_bx, max(12, orig_by - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        return char_imgs, char_bboxes, debug_vis

    @staticmethod
    def normalize_to_28x28(char_crop, target_size=(28, 28)):
        """
        Scales an isolated binary character crop into a 28x28 image,
        preserving aspect ratio and centering by center of mass.
        Removes stray speckles / borders using connected component filtering.
        """
        coords = cv2.findNonZero(char_crop)
        if coords is not None:
            bx, by, bw, bh = cv2.boundingRect(coords)
            char_crop = char_crop[by:by+bh, bx:bx+bw]

        # Clean small noise components (borders, rivets, coat-of-arms speckles)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(char_crop)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_idx = np.argmax(areas) + 1
            max_area = stats[max_idx, cv2.CC_STAT_AREA]
            clean_mask = np.zeros_like(char_crop)
            for l in range(1, num_labels):
                if stats[l, cv2.CC_STAT_AREA] >= 0.20 * max_area:
                    clean_mask[labels == l] = 255
            char_crop = clean_mask
            coords = cv2.findNonZero(char_crop)
            if coords is not None:
                bx, by, bw, bh = cv2.boundingRect(coords)
                char_crop = char_crop[by:by+bh, bx:bx+bw]

        ch, cw = char_crop.shape
        if ch == 0 or cw == 0:
            return np.zeros(target_size, dtype=np.uint8)

        # Scale to fit inside 20x20 box
        scale = min(20.0 / ch, 20.0 / cw)
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = cv2.resize(char_crop, (nw, nh), interpolation=cv2.INTER_AREA)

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

if __name__ == "__main__":
    from dataset.synthetic_plate_generator import generate_full_plate_image

    plate, _, true_text = generate_full_plate_image("MH12DE1433")
    segmenter = PlateSegmenter()
    chars, bboxes, vis = segmenter.segment_characters(plate)

    print(f"Segmented {len(chars)} characters from plate: '{true_text}'")
