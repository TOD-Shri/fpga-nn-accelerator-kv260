# Extension Prototype: 36-Class Alphanumeric ANPR (`0–9`, `A–Z`)

> **Status: Software-Verified Prototype (Not Yet Synthesized into Bitstream)**
>
> This folder documents ongoing follow-on work extending the quantized MLP architecture from 10 MNIST digits to **36 alphanumeric classes** (`0–9`, `A–Z`) for Indian license plate recognition (ANPR). Currently:
> - **YOLOv8 plate detection** (`yolov8_plate.onnx`, excluded from git by size) and **OpenCV segmentation** run in software on the ARM CPU.
> - **36-class QAT training** (`train_anpr_alphanumeric.py`) and **Vivado BRAM `.coe` export** (`coe_anpr/`) are complete.
> - **Integer inference** runs in `model/anpr_model.py` (`FastANPRInferenceEngine`), which matches the exact `>>> 9` / `>>> 8` RTL bit-shift math.
> - **Next step:** Update `rtl/NN.v` (`OUTPUT_SIZE = 36`, `predicted_class [5:0]`) and `rtl/argmax.v` (36-way comparator), load `coe_anpr/*.coe` into updated BRAM IPs, synthesize a KV260 bitstream, and measure real silicon accuracy/latency on a held-out real-world plate dataset.

## Contents
- `train_anpr_alphanumeric.py` — Two-phase PyTorch STE QAT for 36 classes + `.coe` exporter.
- `model/anpr_model.py` — `ANPR_HardwareNet` PyTorch module, bit-exact NumPy integer inference engine, and cycle-by-cycle 3-stage pipeline simulator.
- `segmentation/plate_segmenter.py` — Multi-threshold (Otsu + adaptive Gaussian + morphology) character slicer and 28×28 center-of-mass normalizer.
- `dataset/synthetic_plate_generator.py` — Synthetic Indian plate/glyph generator for training and smoke testing.
- `coe_anpr/` — Quantized `int8` weight and `int32` bias `.coe` files ready for Vivado BRAM IP initialization.
