# Extension Prototype: 36-Class Alphanumeric ANPR (`0–9`, `A–Z`)

> **Status: Software-Verified Prototype (Not Yet Synthesized into Bitstream)**
>
> This folder documents ongoing follow-on work extending the quantized MLP architecture from 10 MNIST digits to **36 alphanumeric classes** (`0–9`, `A–Z`) for Indian license plate recognition (ANPR). Currently:
> - **YOLOv8 plate detection** (`yolov8_plate.onnx`, excluded from git by size) and **OpenCV segmentation** run in software on the ARM CPU.
> - **36-class QAT training** (`train_anpr_alphanumeric.py`) and **Vivado BRAM `.coe` export** (`coe_anpr/`) are complete.
> - **Integer inference** runs in `model/anpr_model.py` (`FastANPRInferenceEngine`), which matches the exact `>>> 9` / `>>> 8` RTL bit-shift math.
> - **Next step:** Update `rtl/NN.v` (`OUTPUT_SIZE = 36`, `predicted_class [5:0]`) and `rtl/argmax.v` (36-way comparator), load `coe_anpr/*.coe` into updated BRAM IPs, synthesize a KV260 bitstream, and measure real silicon accuracy/latency on a held-out real-world plate dataset.

## Software Prototype Visual Outputs

<p align="center">
  <img src="docs/anpr_synthetic_results_grid.png" alt="36-class ANPR software prototype recognizing 4 synthetic Indian plates" width="760"><br>
  <sub>Synthetic Indian license plate benchmark (<code>MH12DE1433</code>, <code>DL4CAF5032</code>, <code>KA01AB9876</code>, <code>HR26DK8392</code>) — 100% character accuracy via bit-exact integer NumPy engine.</sub>
</p>

<table>
  <tr>
    <td align="center" width="65%">
      <img src="docs/anpr_mh12de1433_segmented.png" alt="Real car plate MH12DE1433 cleanly segmented into 10 characters" width="480"><br>
      <sub>Real vehicle plate crop cleanly segmented into 10 character boxes (<code>1..10</code>)</sub>
    </td>
    <td align="center" width="35%">
      <img src="docs/anpr_36class_glyphs.png" alt="36-class alphanumeric glyph dataset grid" width="220"><br>
      <sub>36-class (<code>0–9</code>, <code>A–Z</code>) glyph grid</sub>
    </td>
  </tr>
</table>

*Acknowledgement: YOLOv8 plate detector weights (`yolov8_plate.onnx`, excluded from git by size) provided by **Vivek Kurle**.*

## Contents
- `train_anpr_alphanumeric.py` — Two-phase PyTorch STE QAT for 36 classes + `.coe` exporter.
- `model/anpr_model.py` — `ANPR_HardwareNet` PyTorch module, bit-exact NumPy integer inference engine, and cycle-by-cycle 3-stage pipeline simulator.
- `segmentation/plate_segmenter.py` — Multi-threshold (Otsu + adaptive Gaussian + morphology) character slicer and 28×28 center-of-mass normalizer.
- `dataset/synthetic_plate_generator.py` — Synthetic Indian plate/glyph generator for training and smoke testing.
- `coe_anpr/` — Quantized `int8` weight and `int32` bias `.coe` files ready for Vivado BRAM IP initialization.
