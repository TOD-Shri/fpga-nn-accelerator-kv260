`timescale 1ns / 1ps
// ============================================================
// NN_tb_new.v - Testbench for NN_sim (PYNQ Style Simulation)
// Tests digit 6 and verifies predicted_digit = 6
// ============================================================
module NN_tb_new;

// Clock and reset
reg clk = 0;
reg rst = 1;
reg start = 0;
always #5 clk = ~clk;   // 100MHz clock, 10ns period

// Comparison signals for Waveform
reg  [3:0] true_digit;
wire [3:0] predicted_digit;
wire       done;
reg        prediction_match;

// Pixel input
reg [784*8-1:0] pixel_in_flat;

// BRAM address/data wires
wire [16:0] l0_w_addr;
wire [6:0]  l0_b_addr;
wire [12:0] l1_w_addr;
wire [5:0]  l1_b_addr;
wire [9:0]  l2_w_addr;
wire [3:0]  l2_b_addr;
reg signed [7:0]  l0_w_data;
reg signed [31:0] l0_b_data;
reg signed [7:0]  l1_w_data;
reg signed [31:0] l1_b_data;
reg signed [7:0]  l2_w_data;
reg signed [31:0] l2_b_data;

// Weight memories
reg signed [7:0]  l0_weights [0:100351];
reg signed [31:0] l0_biases  [0:127];
reg signed [7:0]  l1_weights [0:8191];
reg signed [31:0] l1_biases  [0:63];
reg signed [7:0]  l2_weights [0:639];
reg signed [31:0] l2_biases  [0:9];

// Instantiate NN_sim
NN_sim dut (
    .clk            (clk),
    .rst            (rst),
    .start          (start),
    .pixel_in_flat  (pixel_in_flat),
    .predicted_digit(predicted_digit),
    .done           (done),
    .l0_w_addr      (l0_w_addr),
    .l0_w_data      (l0_w_data),
    .l0_b_addr      (l0_b_addr),
    .l0_b_data      (l0_b_data),
    .l1_w_addr      (l1_w_addr),
    .l1_w_data      (l1_w_data),
    .l1_b_addr      (l1_b_addr),
    .l1_b_data      (l1_b_data),
    .l2_w_addr      (l2_w_addr),
    .l2_w_data      (l2_w_data),
    .l2_b_addr      (l2_b_addr),
    .l2_b_data      (l2_b_data)
);

// BRAM read logic - 1 clock latency
always @(posedge clk) begin
    l0_w_data <= l0_weights[l0_w_addr];
    l0_b_data <= l0_biases[l0_b_addr];
    l1_w_data <= l1_weights[l1_w_addr];
    l1_b_data <= l1_biases[l1_b_addr];
    l2_w_data <= l2_weights[l2_w_addr];
    l2_b_data <= l2_biases[l2_b_addr];
end

reg [7:0] test_pixels [0:783];
integer i;

initial begin
    true_digit       = 4'd6;
    prediction_match = 1'b0;

    $display("==================================================");
    $display("   Starting PYNQ-Style Neural Network Simulation");
    $display("==================================================");

    // Load weights from .mem files
    $readmemh("layer0_weights.mem", l0_weights);
    $readmemh("layer0_biases.mem",  l0_biases);
    $readmemh("layer1_weights.mem", l1_weights);
    $readmemh("layer1_biases.mem",  l1_biases);
    $readmemh("layer2_weights.mem", l2_weights);
    $readmemh("layer2_biases.mem",  l2_biases);

    // Load test image pixels (digit 6)
    $readmemh("test_pixels_digit6.mem", test_pixels);

    // Flatten pixels into input bus
    for (i = 0; i < 784; i = i + 1) begin
        pixel_in_flat[i*8 +: 8] = test_pixels[i];
    end

    // Reset sequence
    rst = 1;
    repeat(10) @(posedge clk);
    rst = 0;
    repeat(5) @(posedge clk);

    // Trigger start pulse
    $display("[%0t ns] Triggering inference start...", $time);
    start = 1;
    @(posedge clk);
    start = 0;

    // Wait for done
    $display("[%0t ns] Waiting for neural network done...", $time);
    wait(done == 1);
    @(posedge clk);

    prediction_match = (predicted_digit == true_digit);

    $display("==================================================");
    $display("   🎯 INFERENCE RESULT (PYNQ Simulation Style)");
    $display("--------------------------------------------------");
    $display("   True Digit:      %0d", true_digit);
    $display("   Predicted Digit: %0d", predicted_digit);
    if (prediction_match)
        $display("   Match Status:    ✅ PASS - Correctly predicted %0d!", predicted_digit);
    else
        $display("   Match Status:    ❌ FAIL - Expected %0d, got %0d", true_digit, predicted_digit);
    $display("   Inference Time:  %0t ns", $time);
    $display("==================================================");

    #100;
    $finish;
end

// Timeout safety
initial begin
    #50000000;
    $display("TIMEOUT - done never asserted");
    $finish;
end

endmodule
