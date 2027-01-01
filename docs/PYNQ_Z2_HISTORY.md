# PYNQ-Z2 Baseline & Migration History

This project began on the **Digilent PYNQ-Z2** (Zynq-7020, `xc7z020-1clg400c`) before migrating to the **AMD Xilinx Kria KV260** (Zynq UltraScale+ MPSoC, `xck26-sfvc784-2LV-c`).

## Evolution Summary

| Stage | Platform | Accuracy | Compute Latency | Key Engineering Milestone |
| :--- | :--- | :---: | :---: | :--- |
| **v1 — PYNQ-Z2 Baseline** | Zynq-7020 (`xc7z020`) | 94.84% *(Black Book; 93.0% v1)* | 8.8 ms *(~25 MHz)* | First silicon deployment, BRAM `RD_BUF` fix, sticky `done_latch`, Jupyter overlay & USB camera web GUI |
| **v2 — KV260 Initial Port** | Kria KV260 (`xck26`) | 89.20%–91.40% *(pre-QAT)* | ~2.20 ms | Resolved 128-bit SmartConnect byte-lane drop using `test_16.c`, Linux UIO (`/dev/uio4`) driver, `xmutil` DTBO overlay |
| **v3 — KV260 Golden QAT** | Kria KV260 (`xck26`) | **97.73%** *(10,000 MNIST)* | **2.198 ms** *(263.5 FPS)* | PyTorch STE Quantization-Aware Training matching RTL shifts (`>>> 9`, `>>> 8`), INA260 power telemetry (**3.33 W**), 33.3 °C headless operation |

## Verified PYNQ-Z2 Vivado Implementation Figures
- **Timing Closure:** `WNS = +14.341 ns`, `WHS = +0.064 ns`, `WPWS = +19.020 ns`, **0 failing endpoints** across `33,791` total.
- **Vivado On-Chip Power:** **`1.693 W`** (`1.553 W` dynamic, `0.139 W` static; `PS7: 1.525 W`, `Clocks: 0.011 W`, `Signals: 0.009 W`, `Logic: 0.007 W`, `BRAM: 0.002 W`, `DSP: <0.001 W`), `44.5 °C` junction temperature.
- **DRC Status:** **No Violations Found.**

<table>
  <tr>
    <td align="center" width="50%"><img src="images/outputs/pynq_z2_live_digit9.png" alt="PYNQ-Z2 live Digit 9" width="400"><br><sub>Live PYNQ-Z2 Camera — Digit 9</sub></td>
    <td align="center" width="50%"><img src="images/outputs/pynq_z2_block_design.png" alt="PYNQ-Z2 Block Design" width="400"><br><sub>PYNQ-Z2 Block Design (AXI GP0 @ <code>0x40000000</code>)</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="images/outputs/vivado_timing_pynq_z2.png" alt="PYNQ-Z2 timing summary" width="400"><br><sub>Timing: WNS +14.341 ns, 0 failing</sub></td>
    <td align="center" width="50%"><img src="images/outputs/vivado_power_pynq_z2.png" alt="PYNQ-Z2 power summary" width="400"><br><sub>Power: 1.693 W on-chip (Tj 44.5 °C)</sub></td>
  </tr>
</table>

## Hardware Flow Differences

| Aspect | PYNQ-Z2 (Zynq-7000) | Kria KV260 (Zynq UltraScale+) |
| :--- | :--- | :--- |
| **CPU (PS)** | Dual-core ARM Cortex-A9 (32-bit) | Quad-core ARM Cortex-A53 (64-bit) |
| **FPGA Fabric (PL)** | Artix-7 class (28 nm) | UltraScale+ FinFET+ (16 nm) |
| **PS→PL Bus** | `M_AXI_GP0` (32-bit) | `M_AXI_HPM0_LPD` (128-bit) → `axi_smc` → 32-bit AXI4-Lite |
| **Overlay Loader** | PYNQ Python `Overlay("*.bit")` | Linux FPGA Manager (`xmutil loadapp`) + `.dtbo` + `/dev/uio4` |
| **Power Measurement** | Estimated (~2.0–2.5 W) | On-board TI INA260 digital power monitor (`hwmon`) |
