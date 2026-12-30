# System & Microarchitecture Deep Dive

This document details the RTL microarchitecture, fixed-point quantization arithmetic, AXI4-Lite register map, and cycle-accurate latency model of the **784 → 128 → 64 → 10** neural network accelerator implemented on the **AMD Xilinx Kria KV260** (`xck26-sfvc784-2LV-c`).

<p align="center">
  <img src="images/kv260_accelerator_architecture.svg" alt="Verified AMD Kria KV260 Quantized MLP Accelerator Architecture" width="960">
</p>

## 1. Network Topology & Parameter Footprint

| Layer | Dimensions | Weights | Biases | Activation / Scaling | BRAM IP Mapping |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Layer 0** | `784 → 128` | `100,352 × int8` | `128 × int32` | ReLU → `>>> 9` → clip `[-128, 127]` | `blk_mem_gen_1` (W), `blk_mem_gen_0` (B) |
| **Layer 1** | `128 → 64` | `8,192 × int8` | `64 × int32` | ReLU → `>>> 8` → clip `[-128, 127]` | `blk_mem_gen_3` (W), `blk_mem_gen_2` (B) |
| **Layer 2** | `64 → 10` | `640 × int8` | `10 × int32` | Linear → 10-way `argmax` | `blk_mem_gen_5` (W), `blk_mem_gen_4` (B) |
| **Total** | — | **109,184** | **202** | **109,386 total parameters** | **28.5 BRAM tiles** (`26 RAMB36E2`, `5 RAMB18E2`) |

> Note: Since inputs are in `[0, 127]` and `relu.v` clamps negative values to `0`, post-ReLU shifted activations remain in `[0, 127]` before entering Layers 1 and 2.

## 2. Fixed-Point Arithmetic & QAT Match

Both PyTorch QAT (`training/train_qat_mnist.py`) and Verilog RTL (`rtl/NN.v`, `rtl/mac_unit.v`) execute identical integer arithmetic:

1. **Input Quantization:** 8-bit grayscale pixels `[0, 255]` are scaled to signed positive integers `[0, 127]`:
   ```text
   x_q = clip(round(x / 255 * 127), 0, 127)
   ```
2. **2-Stage Pipelined MAC (`rtl/mac_unit.v`):**
   - Stage 1: `product_reg <= weight * pixel` (`signed 8b × signed 8b → signed 16b`)
   - Stage 2: `acc <= acc + sign_extend(product_reg)` (`signed 32b` accumulator; max worst-case L0 sum `784 × 127 × 127 = 12,645,136 < 2^24`, leaving >8 bits of headroom).
3. **Bias Addition & Re-Quantization:**
   - Bias (`signed 32b`) is added after the MAC pipeline drains (`SAVE` state).
   - `relu.v` zeroes negative values (`val[31] == 1'b1 ? 32'd0 : val`).
   - Arithmetic right-shift (`>>> 9` for Layer 0, `>>> 8` for Layer 1) followed by saturating clip to signed 8-bit `[-128, 127]`.
4. **Output Classification (`rtl/argmax.v`):**
   - Combinational comparator across the 10 signed 32-bit Layer 2 scores produces `predicted_digit [3:0]`.

## 3. `fc_layer.v` Finite State Machine (8 States)

```text
IDLE ──(start_latch)──► RST_MAC ──► RD_ADDR ──► RD_BUF ──► RD_WAIT ──┐
  ▲                                               ▲                  │ (input_idx < INPUT_SIZE-1)
  │                                               └──────────────────┘
  └── FINISH ◄── SAVE ◄── DRAIN (2 cycles) ◄─────────────────────────┘ (last input)
                   │
                   └──(neuron_idx < OUTPUT_SIZE-1)──► RST_MAC
```

- **`start_latch`:** Captures single-cycle `start` pulses so handshakes between layers are never missed.
- **`RD_BUF` (BRAM Latency Fix):** Xilinx Block RAM has 1-cycle synchronous read latency. Idling one cycle between presenting `w_addr` and capturing `w_data` in `RD_WAIT` guarantees exact alignment between `weight[n, i]` and `pixel[i]`.
- **`DRAIN` (2 cycles):** Flushes the 2-stage `mac_unit` multiply + accumulate pipeline before adding `bias_saved`.

## 4. Exact Cycle Count & Clock-Frequency Reconciliation

Each neuron executes:
- `RST_MAC` (1) + `RD_ADDR` (1) + `INPUT_SIZE × 2` (`RD_BUF` + `RD_WAIT`) + `DRAIN` (2) + `SAVE` (1) = `2 × INPUT_SIZE + 5` cycles, plus `FINISH` (1) per layer:

| Layer | Neurons | Inputs | Cycles Formula | Exact Cycles |
| :--- | ---: | ---: | :--- | ---: |
| Layer 0 | 128 | 784 | `128 × (2×784 + 5) + 1` | **201,345** |
| Layer 1 | 64 | 128 | `64 × (2×128 + 5) + 1` | **16,705** |
| Layer 2 | 10 | 64 | `10 × (2×64 + 5) + 1` | **1,331** |
| **Total** | — | — | **Sequential (`NN.v`)** | **219,381** |

- At **25 MHz** (`40 ns` period — PYNQ-Z2 baseline & Vivado constraint in `design_1.bd`): `219,381 × 40 ns = 8.775 ms` (matches ~8.8 ms reported on PYNQ-Z2).
- At **~100 MHz** (`10 ns` period — testbench `NN_tb_new.v` & KV260 live silicon `pl_clk0`): `219,381 × 10 ns = 2.194 ms` (matches measured **2.198 ms** mean latency with ~4 µs AXI polling overhead).

> **Timing Closure Note:** Vivado `design_1_wrapper_timing_summary_routed.rpt` constrains `clk_pl_0` at `40.0 ns` (25 MHz) with `WNS = +28.151 ns`, giving a worst-case slow-corner critical path of `11.849 ns` (**Fmax ≈ 84.4 MHz**). On physical silicon at 33.3 °C typical corner, `pl_clk0` remained at the firmware's ~100 MHz default (since `kria_mnist_overlay.py` writes to `0xFD1A0060` in CRF_APB rather than ZynqMP's `PL0_REF_CTRL` in CRL_APB at `0xFF5E00C0`), executing accurately at 97.73%. Closing formal Vivado timing at ≥100 MHz (by pipelining the `neuron_idx * INPUT_SIZE` address multiply) is explicitly tracked on the roadmap.

## 5. AXI4-Lite Register Map (`rtl/NN_top.v`, Base `0x8000_0000`)

| Word Offset | Byte Offset | Access | Signal | Description |
| :--- | :--- | :---: | :--- | :--- |
| `0 – 783` | `0x000 – 0xC3C` | R/W | `pixel_mem[0..783]` | 28×28 quantized pixel input buffer (LSB `[7:0]` stored per word) |
| `784` | `0xC40` | R/W | `start_request` | Rising edge triggers single-cycle `nn_start` pulse |
| `785`, `800` | `0xC44`, `0xC80` | RO | `nn_predicted_digit` | Predicted digit `[3:0]` (`0–9`) |
| `786`, `796` | `0xC48`, `0xC70` | RO | `done_latch` | Sticky completion flag (cleared on next `nn_start`) |
| `787` | `0xC4C` | RO | `start_request` | Echo of control register |
| `788` | `0xC50` | RO | `debug_pix0` | Loopback probe for `pixel_mem[0]` |
| `789` | `0xC54` | RO | `debug_pix100` | Loopback probe for `pixel_mem[100]` |
| `790` | `0xC58` | RO | `start_pulse_count` | Cumulative `nn_start` pulses |
| `791`, `808` | `0xC5C`, `0xCA0` | RO | `last_write_addr` | Last captured AXI write address (`[11:0]`) |
| `792`, `812` | `0xC60`, `0xCB0` | RO | `last_write_data` | Last captured AXI write data (`[31:0]`) |
| `793`, `804` | `0xC64`, `0xC90` | RO | `write_count` | Cumulative committed AXI writes |

*Alias offsets (`796`, `800`, `804`, `808`, `812`) were retained during 128-bit bus-lane debug probing to observe alignment across `ADDR[3:2]` boundaries.*

## 6. Standalone Experimental Pipeline (`rtl/experimental/NN_pipelined.v`)

`NN_pipelined.v` demonstrates adding inter-stage pipeline registers (`pipe_l0_relu_8b`, `pipe_l1_relu_8b`) and independent per-layer handshake flags (`l0_busy`, `l1_busy`, `l2_busy`) so Layer 0, Layer 1, and Layer 2 can overlap consecutive inputs without structural BRAM conflicts.

- **Important Caveat:** Because the three stages are currently unbalanced (`L0 = 201,345`, `L1 = 16,705`, `L2 = 1,331` cycles), an overlapped throughput pipeline alone is bottlenecked by `L0`, yielding a theoretical steady-state speedup of `219,381 / 201,345 ≈ 1.09×` (not `3×`). Achieving near-balanced stages requires parallelizing Layer 0 MACs (e.g., 12–16 DSP48E2 lanes in parallel, utilizing <2% of the KV260's 1,248 DSPs).
- `NN_pipelined.v` is standalone RTL and is **not** instantiated in the currently synthesized `design_1.bd` bitstream.
