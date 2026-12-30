# Quantized Neural Network FPGA Accelerator — AMD Kria KV260 & PYNQ-Z2

[![Platform](https://img.shields.io/badge/Target-AMD%20Kria%20KV260%20%7C%20PYNQ--Z2-blue)](#hardware-results-full-10000-mnist-silicon-benchmark)
[![HDL](https://img.shields.io/badge/RTL-Verilog%20%28Vivado%202026.1%29-orange)](rtl/)
[![Accuracy](https://img.shields.io/badge/MNIST%2010k%20Silicon-97.73%25-brightgreen)](results/benchmark_results.json)
[![Latency](https://img.shields.io/badge/Latency-2.198%20ms%20%28%CF%83%20%3D%200.001%20ms%29-informational)](#hardware-results-full-10000-mnist-silicon-benchmark)
[![Power](https://img.shields.io/badge/INA260%20Power-3.33%20W-yellow)](#resource-utilization--power-vivado-20261-post-route)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

Silicon-verified **int8-quantized 784 → 128 → 64 → 10 MLP accelerator** written from scratch in synthesizable **Verilog RTL** with on-chip Block RAM weight storage, a custom **AXI4-Lite** register interface, **PyTorch Quantization-Aware Training (QAT)** bit-exact to RTL bit-shifts, and a zero-copy **Linux UIO (`/dev/uio4`)** host stack on the **AMD Xilinx Kria KV260** (`xck26-sfvc784-2LV-c`).

> **Key Outcome:** Upgraded from the Digilent PYNQ-Z2 baseline (**93.0%**, **8.8 ms**) to the Kria KV260 (**97.73%** on all **10,000** official MNIST test images, **2.198 ms** deterministic latency, **263.5 FPS** end-to-end including Python MMIO pixel writes, **3.33 W** measured board power, **7.326 mJ/inference**, **33.3 °C** die temperature) — using **<10% LUTs**, **<20% BRAM**, and **1 DSP48E2**.

---

## Architecture Overview

<p align="center">
  <img src="docs/images/kv260_accelerator_architecture.svg" alt="Verified AMD Kria KV260 Quantized MLP Accelerator Architecture (design_1_wrapper / NN_top / NN)" width="960">
</p>

| Component | Details |
| :--- | :--- |
| **Network Topology** | `784 → 128 (ReLU) → 64 (ReLU) → 10 (Argmax)` — **109,184 weights + 202 biases = 109,386 parameters** |
| **Quantization** | `int8` weights `[-128, 127]`, `uint8` pixels scaled `[0, 127]`, `int32` biases & accumulators |
| **Activation / Rescaling** | Combinational ReLU + hardware arithmetic right-shifts (`>>> 9` for Layer 0, `>>> 8` for Layer 1) + saturating clip `[-128, 127]` |
| **Compute Engine** | 8-state sequential FSM (`rtl/fc_layer.v`) driving a 2-stage pipelined signed MAC (`rtl/mac_unit.v`), 1 MAC/layer |
| **Memory** | 6 on-chip Block RAM IPs (`blk_mem_gen_0..5`) initialized with QAT `.coe` files (**28.5 / 144 BRAM tiles**) |
| **PS ↔ PL Interface** | ZynqMP `M_AXI_HPM0_LPD` (**128-bit**) → AXI SmartConnect (`axi_smc` downsizer) → 32-bit AXI4-Lite slave (`0x8000_0000`, 4 KB) |
| **Linux Runtime** | Dynamic overlay via `xmutil loadapp kria_mnist` + Device Tree Overlay (`generic-uio` → `/dev/uio4`) + Python `mmap`/`ctypes` driver |

<details>
<summary><b>End-to-End Hardware / Software Development Flow (click to expand)</b></summary>
<p align="center">
  <img src="docs/images/pynq_kria_dual_architecture_diagram.png" alt="End-to-End Hardware/Software Flow" width="760">
</p>
</details>

---

## Hardware Results (Full 10,000 MNIST Silicon Benchmark)

Measured on physical **Kria KV260** silicon via [`sw/benchmark_mnist_hardware.py`](sw/benchmark_mnist_hardware.py) — raw output stored in [`results/benchmark_results.json`](results/benchmark_results.json).

| Metric | PYNQ-Z2 Baseline *(v1)* | Kria KV260 *(n = 1,000)* | **Kria KV260 *(n = 10,000)*** |
| :--- | :---: | :---: | :---: |
| **FPGA Part** | `xc7z020-1clg400c` | `xck26-sfvc784-2LV-c` | **`xck26-sfvc784-2LV-c`** |
| **Quantization / Training** | 8-bit PTQ | PyTorch STE QAT (bit-exact) | **PyTorch STE QAT (bit-exact)** |
| **Classification Accuracy** | 93.0% *(reported)* | 97.40% (974 / 1,000) | **97.73% (9,773 / 10,000)** |
| **Compute Latency (mean)** | 8.800 ms | 2.198 ms (σ = 0.001 ms) | **2.198 ms (min 2.197, max 2.251, σ = 0.001 ms)** |
| **End-to-End Throughput** | ~113.6 FPS *(1/latency)* | 257.8 FPS | **263.5 FPS** *(37.94 s incl. 784-px Python MMIO writes)* |
| **Board Power (INA260)** | ~2.0–2.5 W *(est.)* | 3.368 W | **3.333 W (3,332.6 mW)** |
| **Energy / Inference** | ~22.0 mJ *(est.)* | 7.404 mJ | **7.326 mJ** |
| **Die Temperature (AMS)** | — | 33.4 °C | **33.3 °C** *(headless, passive)* |

*(Pre-QAT hardware deployment scored 89.20%–91.40% on 10k MNIST; QAT retraining matched to exact `>>> 9` / `>>> 8` RTL bit-shifts closed the gap to **97.73%**.)*

<p align="center">
  <img src="docs/images/confusion_matrix_10k.svg" alt="Kria KV260 10x10 Silicon Confusion Matrix on 10,000 MNIST" width="720">
</p>

<p align="center">
  <img src="docs/images/per_class_metrics_10k.svg" alt="Per-Class Precision Recall F1 on 10,000 MNIST" width="740">
</p>

---

## Resource Utilization & Power (Vivado 2026.1 Post-Route)

All figures extracted directly from the checked-in Vivado implementation reports in [`results/vivado_reports/`](results/vivado_reports/):

<p align="center">
  <img src="docs/images/kv260_resources_and_power.svg" alt="KV260 Post-Route Resource Utilization and Power Breakdown" width="740">
</p>

| Metric | Value | Source Report |
| :--- | :--- | :--- |
| **CLB LUTs** | `11,519 / 117,120` (**9.84%**) | `design_1_wrapper_utilization_placed.rpt` |
| **CLB Registers (FFs)** | `12,505 / 234,240` (**5.34%**) | `design_1_wrapper_utilization_placed.rpt` |
| **Block RAM Tiles** | `28.5 / 144` (**19.79%**) — `26 RAMB36E2`, `5 RAMB18E2` | `design_1_wrapper_utilization_placed.rpt` |
| **DSP48E2** | `1 / 1,248` (**0.08%**) | `design_1_wrapper_utilization_placed.rpt` |
| **Routing Errors** | **0** (`21,010 / 21,010` routable nets) | `design_1_wrapper_route_status.rpt` |
| **Timing (`clk_pl_0` @ 40 ns / 25 MHz)** | `WNS = +28.151 ns`, `WHS = +0.008 ns`, `WPWS = +18.500 ns`, **0 failing endpoints** (`37,615` total) | `design_1_wrapper_timing_summary_routed.rpt` |
| **Estimated On-Chip Power** | `2.725 W` (`2.413 W` PS8, `0.301 W` PL static, **`0.011 W` PL dynamic**), `31.3 °C` Tj | `design_1_wrapper_power_routed.rpt` |

---

## Debugging War Story: The 128-Bit AXI SmartConnect Byte-Lane Trap

The most instructive engineering moment of this project happened during Kria KV260 bring-up: **Vivado behavioral simulation passed 100%, yet physical hardware predicted Digit `8` for every single image.**

Writing a bare-metal C MMIO probe ([`sw/c_diag/test_16.c`](sw/c_diag/test_16.c)) with explicit ARM `dmb sy` barriers and on-chip debug capture registers (`last_write_addr`, `last_write_data`, `write_count`) revealed:

```text
Word 0 (byte 0x000) wrote 0xA0000000 -> captured data=0xA0000000  PASS
Word 1 (byte 0x004) wrote 0xA0000101 -> captured data=0x00000000  DROPPED
Word 2 (byte 0x008) wrote 0xA0000202 -> captured data=0x00000000  DROPPED
Word 3 (byte 0x00C) wrote 0xA0000303 -> captured data=0x00000000  DROPPED
Word 4 (byte 0x010) wrote 0xA0000404 -> captured data=0xA0000404  PASS
```

- **Root cause:** With `PSU__MAXIGP2__DATA_WIDTH = 32`, AXI SmartConnect bypassed its 128→32 dynamic byte-lane downsizer and only passed lane 0 (`ADDR[3:2] == 00`), silently zeroing **75% of every image**. With activations collapsed by ReLU, Digit `8` (highest positive bias) won `argmax` unconditionally.
- **Fix:** Setting `CONFIG.PSU__MAXIGP2__DATA_WIDTH {128}` forced SmartConnect to instantiate a full data-width downsizer steering all four `ADDR[3:2]` lanes into `NN_top.v`'s 32-bit slave port → **16/16 PASS** immediately.

Read all 5 root-cause debugging case studies (including the **BRAM 1-cycle `RD_BUF` latency fix**, sticky **`done_latch`**, and **OOM-safe sequential Vivado OOC synthesis**) in **[`docs/DEBUGGING_CASE_STUDY.md`](docs/DEBUGGING_CASE_STUDY.md)**.

---

## Engineering Honesty & Known Limitations

To keep every technical claim reproducible and strictly backed by RTL and silicon reports:

1. **Vivado Timing Constraint vs. Live Silicon Clock:** `fc_layer.v` executes exactly **219,381 clock cycles** (`L0=201,345`, `L1=16,705`, `L2=1,331`). At 25 MHz that is `8.775 ms` (PYNQ-Z2); measured KV260 latency of **`2.198 ms`** corresponds to `pl_clk0 ≈ 100 MHz` (default PS clock left active on silicon because `kria_mnist_overlay.py` writes `0xFD1A0060` in CRF_APB rather than ZynqMP's `PL0_REF_CTRL` in CRL_APB at `0xFF5E00C0`). Meanwhile, Vivado's routed slow-corner timing report constrains `clk_pl_0` at `40 ns` (25 MHz) with `WNS = +28.151 ns` → **`Fmax ≈ 84.4 MHz`**. Formally closing timing at ≥100 MHz (by pipelining the `neuron_idx * INPUT_SIZE` address multiply) is the #1 item on the roadmap.
2. **Serial MAC Architecture (`1 DSP`):** Because layers run sequentially with 1 MAC per layer, `NN_top` uses only `1 / 1,248` DSP48E2 slices (most 8×8 multiplies mapped into LUTs). Throughput is further bounded by Python's 784-word scalar MMIO write loop (`263.5 FPS` end-to-end vs `~455 FPS` pure accelerator compute).
3. **Experimental / Follow-On Work Clearly Separated:**
   - [`rtl/experimental/NN_pipelined.v`](rtl/experimental/NN_pipelined.v) is a standalone 10-class inter-layer pipelined RTL prototype (**not** synthesized in `design_1.bd`); because `L0` dominates cycle count, balanced speedup requires parallelizing Layer 0 MACs.
   - [`extensions/anpr_prototype/`](extensions/anpr_prototype/) contains a **software-verified** 36-class (`0–9`, `A–Z`) ANPR prototype + QAT `.coe` weights prepared for a future hardware port (not yet in a bitstream).

---

## Repository Structure

```text
fpga-nn-accelerator-kv260/
├── rtl/                         # Synthesizable Verilog RTL (NN_top, NN, fc_layer, mac_unit, relu, argmax)
│   └── experimental/            # Standalone NN_pipelined.v inter-layer pipeline prototype
├── sim/                         # Behavioral & AXI4-Lite testbenches + digit .mem test vectors
├── vivado/                      # Vivado 2026.1 TCL build scripts, DTBO (.dts), bootgen (.bif), shell.json
├── weights/                     # Golden QAT int8/int32 weights (.coe for BRAM, .mem for simulation)
├── training/                    # PyTorch STE Quantization-Aware Training scripts matching RTL shifts
├── sw/                          # Zero-copy /dev/uio4 Python driver, OpenCV pipeline, 10k benchmark, CLI
│   └── c_diag/                  # Bare-metal C MMIO prober (test_16.c) with ARM dmb sy barriers
├── extensions/anpr_prototype/   # Follow-on 36-class ANPR software prototype & exported .coe weights
├── results/                     # Raw benchmark_results.json + Vivado post-route .rpt files
└── docs/                        # Architecture deep dive, debugging case study, PYNQ history, diagrams
```

---

## Quickstart

### 1. Behavioral Simulation (`xsim` / Icarus Verilog)
```bash
# In Vivado: add rtl/{fc_layer,mac_unit,relu,argmax}.v, sim/NN_sim.v, and sim/NN_tb_new.v
# Copy weights/mem/* and sim/test_vectors/test_pixels_digit6.mem to the sim working directory
# (naming layer*_weights.mem / layer*_biases.mem as expected by NN_tb_new.v) and run to completion:
vivado -mode batch -source vivado/setup_pynq_sim.tcl
```

### 2. Bit-Exact Quantization-Aware Training (PyTorch)
```bash
pip install -r sw/requirements.txt
python3 training/train_qat_mnist.py
# Outputs golden weights to coe_golden/*.coe and mem_golden/*.mem
```

### 3. Rebuild KV260 Bitstream & Package Overlay (Vivado 2026.1)
```bash
# Step A: Create block design (PS + axi_smc + NN_top + rst_ps8_0_99M)
vivado -mode batch -source vivado/build_kv260.tcl

# Step B: Apply 128-bit MAXIGP2 fix + OOM-safe sequential OOC synthesis + bootgen
vivado -mode batch -source vivado/build_fixed_128bit_bitstream.tcl
```

### 4. Deploy & Benchmark on Kria KV260 (Ubuntu 22.04)
```bash
# Load dynamic FPGA overlay (exposes /dev/uio4 @ 0x8000_0000)
sudo xmutil unloadapp
sudo xmutil loadapp kria_mnist

# Verify all 16 AXI byte lanes (4-lane SmartConnect check)
gcc -O2 sw/c_diag/test_16.c -o test_16 && sudo ./test_16

# Run full 1,000 & 10,000 MNIST silicon benchmark with INA260 power logging
sudo python3 sw/benchmark_mnist_hardware.py
```

---

## Engineering Roadmap

- [ ] Pipeline `neuron_idx * INPUT_SIZE` address generation in `fc_layer.v` and formally close Vivado timing at **≥100 MHz** (fix `PL0_REF_CTRL` address `0xFF5E00C0` in host driver).
- [ ] Parallelize Layer 0 with **16–32 DSP48E2 MAC lanes** (`<3%` of KV260 DSPs) to balance pipeline stages and cut latency below `0.2 ms`.
- [ ] Replace scalar 784-word AXI4-Lite pixel writes with **AXI-DMA / burst transfer** to unlock full compute-bound throughput.
- [ ] Synthesize the **36-class ANPR** accelerator (`extensions/anpr_prototype/coe_anpr/`) into a dedicated KV260 bitstream with end-to-end on-chip evaluation.

---

## Author

**Shrikrushna Sonone** — B.E. Electronics & Telecommunication Engineering, Vidyalankar Institute of Technology, Mumbai (2023–2026)  
Focused on **RTL Design, FPGA Acceleration, SoC Integration & VLSI**.  
GitHub: [@TOD-Shri](https://github.com/TOD-Shri)
