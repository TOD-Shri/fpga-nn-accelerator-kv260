# Hardware Debugging Case Study: Silicon Bring-Up War Stories

Real FPGA engineering happens when behavioral simulation passes 100% and physical silicon disagrees. This log documents the five root-cause bugs found and fixed across the PYNQ-Z2 and Kria KV260 bring-ups.

---

## Case 1 (Critical, Kria KV260): The 128-Bit AXI SmartConnect Byte-Lane Trap

### Symptom
In Vivado behavioral simulation (`sim/tb_NN_top.v`), digits `0, 1, 2, 6` all passed cleanly. After synthesizing the bitstream and loading it onto the physical Kria KV260 via `xmutil`, **every single input image predicted Digit `8`**.

### Diagnosis
Instead of guessing at Python or quantization, we wrote a minimal bare-metal C diagnostic ([`sw/c_diag/test_16.c`](../sw/c_diag/test_16.c)) mapping `/dev/uio4` directly with explicit ARM full-system memory barriers (`dmb sy`), and added diagnostic capture registers (`last_write_addr`, `last_write_data`, `write_count`) inside `NN_top.v`:

```c
for (int w = 0; w < 16; w++) {
    uint32_t val = 0xA0000000 | (w << 8) | w;
    regs[w] = val;
    asm volatile("dmb sy" ::: "memory");
    printf("Word %2d (0x%03X) wrote 0x%08X -> captured data=0x%08X\n",
           w, w * 4, val, regs[792]);
}
```

### Observed Output (Before Fix)
```text
Word 0 (byte 0x000) wrote 0xA0000000 -> captured data=0xA0000000  PASS
Word 1 (byte 0x004) wrote 0xA0000101 -> captured data=0x00000000  FAIL (dropped!)
Word 2 (byte 0x008) wrote 0xA0000202 -> captured data=0x00000000  FAIL (dropped!)
Word 3 (byte 0x00C) wrote 0xA0000303 -> captured data=0x00000000  FAIL (dropped!)
Word 4 (byte 0x010) wrote 0xA0000404 -> captured data=0xA0000404  PASS
```

Only addresses aligned to **16 bytes** (`ADDR[3:2] == 00`) arrived intact. Every write to offsets `+4`, `+8`, and `+12` delivered `0x00000000`.

<p align="center">
  <img src="images/outputs/debug_before_fix_pred8.png" alt="Before 128-bit AXI SmartConnect fix: Kria KV260 batch gallery predicting Digit 8 for d1, d3, d4, d7, d9" width="640"><br>
  <sub><b>Actual pre-fix hardware output:</b> With 75% of pixels zeroed by dropped AXI byte lanes, digits <code>1, 3, 4, 7, 9</code> collapsed to <code>Pred: 8</code> (highest positive bias).</sub>
</p>

### Root Cause
1. In the Zynq UltraScale+ PS (`zynq_ultra_ps_e_0`), the Cortex-A53 AXI master path operates natively across 128 bits (four 32-bit byte lanes mapped by `ADDR[3:2]`).
2. `PSU__MAXIGP2__DATA_WIDTH` had been set to `32`, causing AXI SmartConnect (`axi_smc`) to operate without an active 128→32 dynamic byte-lane steering downsizer — effectively sampling only lane 0 (`[31:0]`).
3. **75% of every MNIST image (3 out of every 4 pixels) was zeroed**, collapsing all neuron activations below zero after ReLU so that Digit `8` (which had the highest positive baseline bias in the original model) won `argmax` unconditionally.

### Fix & Verification
```tcl
set_property CONFIG.PSU__MAXIGP2__DATA_WIDTH {128} [get_bd_cells zynq_ultra_ps_e_0]
validate_bd_design
save_bd_design
```
Exposing the full 128-bit `M_AXI_HPM0_LPD` interface forced SmartConnect to instantiate a full data-width downsizer routing all four `ADDR[3:2]` lanes to `NN_top.v`'s 32-bit `S_AXI_WDATA`. Re-running `test_16` returned **16/16 PASS** across every word offset.

---

## Case 2 (Critical, RTL): BRAM 1-Cycle Read-Latency Misalignment

### Symptom
Every layer produced wrong neuron sums vs. the Python NumPy golden reference, varying by input digit.

### Root Cause
`fc_layer.v` originally transitioned `RD_ADDR → RD_WAIT` in a single cycle. Because Xilinx Block RAM has a 1-cycle synchronous registered read latency, `w_data` sampled during `RD_WAIT` was actually `weight[n, i-1]` instead of `weight[n, i]`, computing `Σ W[n, i-1] × pixel[i]` across all three layers.

### Fix
Added an explicit `RD_BUF` state between `RD_ADDR` and `RD_WAIT` (widening `state` to 4 bits), giving the BRAM one full cycle to register the address and present valid data. Cross-checking against Python showed **128 / 128 Layer 0 neurons matched bit-exact**.

---

## Case 3 (Host/PS-PL): Missed Single-Cycle `nn_done` Pulse

### Root Cause
`fc_layer.v` asserts `done` for exactly one clock cycle (`FINISH` state). Python polling over AXI-Lite easily misses a 10–40 ns pulse.

### Fix
Added a sticky `done_latch` flip-flop in `NN_top.v` that sets on `nn_done` and clears only when the next `nn_start` rising-edge pulse begins.

---

## Case 4 (Host Build): Vivado Out-of-Memory (Signal 9) Crashes

### Root Cause
Launching parallel OOC synthesis (`-jobs 8`) across all 6 BRAM IPs, ZynqMP PS, SmartConnect, and `NN_top` exhausted host RAM.

### Fix
`vivado/build_fixed_128bit_bitstream.tcl` preserves already-synthesized BRAM `.dcp` checkpoints and sequentially synthesizes only modified IPs (`zynq_ultra_ps_e_0`, `axi_smc`, `NN_top_0`) with `-jobs 4`, keeping peak memory comfortably bounded.

---

## Case 5 (Simulation & Preprocessing): Off-by-One Port Width & Normalization

1. **Port Width Mismatch (`NN_sim.v`):** Declared `[783*8-1:0]` instead of `[784*8-1:0]`, silently dropping pixel 783 (bottom-right corner).
2. **Simulation Runtime Default:** Vivado's auto-generated `.tcl` defaulted to `run 1000ns` (~0.045% of the required `~2.2 ms` runtime).
3. **Normalization Mismatch:** Photo preprocessing used per-image adaptive min-max scaling instead of the fixed `[0, 127]` scaling convention used during training, biasing predictions toward Digit `8`.
