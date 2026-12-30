`timescale 1ns / 1ps
// ============================================================
// NN_pipelined.v - Fully Pipelined Hardware Neural Network Accelerator
// Processor-style 3-Stage Multi-Layer Hardware Pipeline
//
// Stage 0: Layer 0 (784 -> 128 MAC, ReLU, >>> 9 shift, clamp [0, 127])
//   |
// [Pipeline Register 0/1: pipe_l0_relu_8b]
//   |
// Stage 1: Layer 1 (128 -> 64 MAC, ReLU, >>> 8 shift, clamp [0, 127])
//   |
// [Pipeline Register 1/2: pipe_l1_relu_8b]
//   |
// Stage 2: Layer 2 (64 -> 10 MAC + Argmax)
//   |
// [Output Register: predicted_digit / output_valid]
//
// Pipeline Behavior:
// - When Character K completes Layer 0, it is latched into pipe_l0_relu_8b.
// - Layer 1 starts computing on Character K.
// - CONCURRENTLY, Layer 0 immediately begins computing Character K+1.
// - When Character K completes Layer 1, it is latched into pipe_l1_relu_8b.
// - Layer 2 starts computing on Character K.
// - Layer 1 starts computing on Character K+1.
// - Layer 0 starts computing on Character K+2.
// - At steady state, ALL 3 LAYERS ARE COMPUTING SIMULTANEOUSLY on 3
//   consecutive characters with ZERO idle cycles!
// ============================================================

module NN_pipelined (
    input                    clk,
    input                    rst,
    input                    input_valid,
    input  [784*8-1:0]       pixel_in_flat,
    output [3:0]             predicted_digit,
    output                   output_valid,
    output                   busy,
    output                   ready_for_next_input
);

wire [16:0]        l0_w_addr;
wire signed [7:0]  l0_w_data;
wire [6:0]         l0_b_addr;
wire signed [31:0] l0_b_data;
wire [12:0]        l1_w_addr;
wire signed [7:0]  l1_w_data;
wire [5:0]         l1_b_addr;
wire signed [31:0] l1_b_data;
wire [9:0]         l2_w_addr;
wire signed [7:0]  l2_w_data;
wire [3:0]         l2_b_addr;
wire signed [31:0] l2_b_data;

// Independent BRAM instances for each layer (ensuring conflict-free parallel access)
blk_mem_gen_1  l0_weight_bram (.clka(clk), .addra(l0_w_addr), .douta(l0_w_data));
blk_mem_gen_0  l0_bias_bram   (.clka(clk), .addra(l0_b_addr), .douta(l0_b_data));
blk_mem_gen_3  l1_weight_bram (.clka(clk), .addra(l1_w_addr), .douta(l1_w_data));
blk_mem_gen_2  l1_bias_bram   (.clka(clk), .addra(l1_b_addr), .douta(l1_b_data));
blk_mem_gen_5  l2_weight_bram (.clka(clk), .addra(l2_w_addr), .douta(l2_w_data));
blk_mem_gen_4  l2_bias_bram   (.clka(clk), .addra(l2_b_addr), .douta(l2_b_data));

wire [128*32-1:0] l0_out_flat;
wire [128*32-1:0] l0_relu_flat;
wire              l0_done;
wire [128*8-1:0]  l0_relu_8b_flat;

wire [64*32-1:0]  l1_out_flat;
wire [64*32-1:0]  l1_relu_flat;
wire              l1_done;
wire [64*8-1:0]   l1_relu_8b_flat;

wire [10*32-1:0]  l2_out_flat;
wire              l2_done;

// Pipeline Registers
reg [128*8-1:0]   pipe_l0_relu_8b;
reg               pipe_l0_valid;
reg [64*8-1:0]    pipe_l1_relu_8b;
reg               pipe_l1_valid;

reg               l0_busy;
reg               l1_busy;
reg               l2_busy;

reg               l0_start_reg;
reg               l1_start_reg;
reg               l2_start_reg;

genvar g;
generate
    // Layer0 output scaling & saturation
    for (g = 0; g < 128; g = g + 1) begin : scale_l0
        wire signed [31:0] l0_shifted;
        assign l0_shifted = $signed(l0_relu_flat[g*32 +: 32]) >>> 9;
        assign l0_relu_8b_flat[g*8 +: 8] =
            (l0_shifted > 32'sd127)  ? 8'sd127  :
            (l0_shifted < -32'sd128) ? -8'sd128 :
            l0_shifted[7:0];
    end

    // Layer1 output scaling & saturation
    for (g = 0; g < 64; g = g + 1) begin : scale_l1
        wire signed [31:0] l1_shifted;
        assign l1_shifted = $signed(l1_relu_flat[g*32 +: 32]) >>> 8;
        assign l1_relu_8b_flat[g*8 +: 8] =
            (l1_shifted > 32'sd127)  ? 8'sd127  :
            (l1_shifted < -32'sd128) ? -8'sd128 :
            l1_shifted[7:0];
    end
endgenerate

// Stage 0: Layer 0 instance
fc_layer #(
    .INPUT_SIZE  (784),
    .OUTPUT_SIZE (128),
    .W_DEPTH     (17),
    .B_DEPTH     (7)
) layer0 (
    .clk          (clk),
    .rst          (rst),
    .start        (l0_start_reg),
    .inputs_flat  (pixel_in_flat),
    .w_addr       (l0_w_addr),
    .w_data       (l0_w_data),
    .b_addr       (l0_b_addr),
    .b_data       (l0_b_data),
    .outputs_flat (l0_out_flat),
    .done         (l0_done)
);

relu #(.SIZE(128)) relu0 (
    .in_flat  (l0_out_flat),
    .out_flat (l0_relu_flat)
);

// Stage 1: Layer 1 instance (reads from pipeline register pipe_l0_relu_8b)
fc_layer #(
    .INPUT_SIZE  (128),
    .OUTPUT_SIZE (64),
    .W_DEPTH     (13),
    .B_DEPTH     (6)
) layer1 (
    .clk          (clk),
    .rst          (rst),
    .start        (l1_start_reg),
    .inputs_flat  (pipe_l0_relu_8b),
    .w_addr       (l1_w_addr),
    .w_data       (l1_w_data),
    .b_addr       (l1_b_addr),
    .b_data       (l1_b_data),
    .outputs_flat (l1_out_flat),
    .done         (l1_done)
);

relu #(.SIZE(64)) relu1 (
    .in_flat  (l1_out_flat),
    .out_flat (l1_relu_flat)
);

// Stage 2: Layer 2 instance (reads from pipeline register pipe_l1_relu_8b)
fc_layer #(
    .INPUT_SIZE  (64),
    .OUTPUT_SIZE (10),
    .W_DEPTH     (10),
    .B_DEPTH     (4)
) layer2 (
    .clk          (clk),
    .rst          (rst),
    .start        (l2_start_reg),
    .inputs_flat  (pipe_l1_relu_8b),
    .w_addr       (l2_w_addr),
    .w_data       (l2_w_data),
    .b_addr       (l2_b_addr),
    .b_data       (l2_b_data),
    .outputs_flat (l2_out_flat),
    .done         (l2_done)
);

argmax answer (
    .scores_flat     (l2_out_flat),
    .predicted_digit (predicted_digit)
);

assign output_valid = l2_done;
assign ready_for_next_input = !l0_busy;
assign busy = l0_busy | l1_busy | l2_busy;

// Pipeline Control FSM & Register Advancing
always @(posedge clk) begin
    if (rst) begin
        pipe_l0_relu_8b <= 0;
        pipe_l0_valid   <= 0;
        pipe_l1_relu_8b <= 0;
        pipe_l1_valid   <= 0;
        l0_busy         <= 0;
        l1_busy         <= 0;
        l2_busy         <= 0;
        l0_start_reg    <= 0;
        l1_start_reg    <= 0;
        l2_start_reg    <= 0;
    end else begin
        l0_start_reg <= 0;
        l1_start_reg <= 0;
        l2_start_reg <= 0;

        // Stage 0 control: Start on external input_valid when Layer 0 is free
        if (input_valid && !l0_busy) begin
            l0_start_reg <= 1;
            l0_busy      <= 1;
        end

        // Stage 0 -> Stage 1 Pipeline Register Update
        if (l0_done) begin
            pipe_l0_relu_8b <= l0_relu_8b_flat;
            pipe_l0_valid   <= 1;
            l0_busy         <= 0; // Layer 0 is now ready for the next input immediately!
            // Launch Layer 1 on the completed output
            l1_start_reg    <= 1;
            l1_busy         <= 1;
        end

        // Stage 1 -> Stage 2 Pipeline Register Update
        if (l1_done) begin
            pipe_l1_relu_8b <= l1_relu_8b_flat;
            pipe_l1_valid   <= 1;
            l1_busy         <= 0; // Layer 1 is now ready for the next input from Layer 0!
            // Launch Layer 2 on the completed output
            l2_start_reg    <= 1;
            l2_busy         <= 1;
        end

        if (l2_done) begin
            l2_busy <= 0; // Layer 2 finished
        end
    end
end

endmodule
