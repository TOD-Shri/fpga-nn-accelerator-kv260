`timescale 1ns / 1ps
// ============================================================
// NN_sim.v - Simulation-only version of NN (no BRAM IPs)
// Used ONLY by NN_tb.v for behavioral simulation.
// Real hardware uses NN.v + NN_top.v instead.
// ============================================================

module NN_sim (
    input                    clk,
    input                    rst,
    input                    start,
    input  [784*8-1:0]       pixel_in_flat,
    output [3:0]             predicted_digit,
    output                   done,

    // weight/bias BRAM ports exposed directly for testbench driving
    output [16:0]            l0_w_addr,
    input  signed [7:0]      l0_w_data,
    output [6:0]             l0_b_addr,
    input  signed [31:0]      l0_b_data,

    output [12:0]            l1_w_addr,
    input  signed [7:0]      l1_w_data,
    output [5:0]             l1_b_addr,
    input  signed [31:0]      l1_b_data,

    output [9:0]             l2_w_addr,
    input  signed [7:0]      l2_w_data,
    output [3:0]             l2_b_addr,
    input  signed [31:0]      l2_b_data
);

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

genvar g;
generate
    for (g = 0; g < 128; g = g + 1) begin : scale_l0
        assign l0_relu_8b_flat[g*8 +: 8] = l0_relu_flat[g*32+16 -: 8];
    end
    for (g = 0; g < 64; g = g + 1) begin : scale_l1
        assign l1_relu_8b_flat[g*8 +: 8] = l1_relu_flat[g*32+16 -: 8];
    end
endgenerate

fc_layer #(
    .INPUT_SIZE  (784), .OUTPUT_SIZE (128), .W_DEPTH (17), .B_DEPTH (7)
) layer0 (
    .clk(clk), .rst(rst), .start(start),
    .inputs_flat(pixel_in_flat),
    .w_addr(l0_w_addr), .w_data(l0_w_data),
    .b_addr(l0_b_addr), .b_data(l0_b_data),
    .outputs_flat(l0_out_flat), .done(l0_done)
);

relu #(.SIZE(128)) relu0 (.in_flat(l0_out_flat), .out_flat(l0_relu_flat));

fc_layer #(
    .INPUT_SIZE  (128), .OUTPUT_SIZE (64), .W_DEPTH (13), .B_DEPTH (6)
) layer1 (
    .clk(clk), .rst(rst), .start(l0_done),
    .inputs_flat(l0_relu_8b_flat),
    .w_addr(l1_w_addr), .w_data(l1_w_data),
    .b_addr(l1_b_addr), .b_data(l1_b_data),
    .outputs_flat(l1_out_flat), .done(l1_done)
);

relu #(.SIZE(64)) relu1 (.in_flat(l1_out_flat), .out_flat(l1_relu_flat));

fc_layer #(
    .INPUT_SIZE  (64), .OUTPUT_SIZE (10), .W_DEPTH (10), .B_DEPTH (4)
) layer2 (
    .clk(clk), .rst(rst), .start(l1_done),
    .inputs_flat(l1_relu_8b_flat),
    .w_addr(l2_w_addr), .w_data(l2_w_data),
    .b_addr(l2_b_addr), .b_data(l2_b_data),
    .outputs_flat(l2_out_flat), .done(l2_done)
);

argmax answer (.scores_flat(l2_out_flat), .predicted_digit(predicted_digit));

assign done = l2_done;

endmodule