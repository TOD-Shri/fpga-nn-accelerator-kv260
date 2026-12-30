// ============================================================
// NN.v - Top Level Neural Network
// 784 -> 128 (relu) -> 64 (relu) -> 10 (argmax)
// Bias ports are 32-bit (matches 32-bit bias BRAMs).
// Layer0 output shift = 9, Layer1 output shift = 8,
// both with saturating clip to signed 8-bit.
// ============================================================
module NN (
    input                    clk,
    input                    rst,
    input                    start,
    input  [784*8-1:0]       pixel_in_flat,
    output [3:0]             predicted_digit,
    output                   done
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

// BRAM IPs (1,3,5 are weights; 0,2,4 are biases)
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

genvar g;
generate
    // Layer0 output: shift = 9, saturating clip to signed 8-bit range
    for (g = 0; g < 128; g = g + 1) begin : scale_l0
        wire signed [31:0] l0_shifted;
        assign l0_shifted = $signed(l0_relu_flat[g*32 +: 32]) >>> 9;
        assign l0_relu_8b_flat[g*8 +: 8] =
            (l0_shifted > 32'sd127)  ? 8'sd127  :
            (l0_shifted < -32'sd128) ? -8'sd128 :
            l0_shifted[7:0];
    end

    // Layer1 output: shift = 8, saturating clip to signed 8-bit range
    for (g = 0; g < 64; g = g + 1) begin : scale_l1
        wire signed [31:0] l1_shifted;
        assign l1_shifted = $signed(l1_relu_flat[g*32 +: 32]) >>> 8;
        assign l1_relu_8b_flat[g*8 +: 8] =
            (l1_shifted > 32'sd127)  ? 8'sd127  :
            (l1_shifted < -32'sd128) ? -8'sd128 :
            l1_shifted[7:0];
    end
endgenerate

fc_layer #(
    .INPUT_SIZE  (784),
    .OUTPUT_SIZE (128),
    .W_DEPTH     (17),
    .B_DEPTH     (7)
) layer0 (
    .clk          (clk),
    .rst          (rst),
    .start        (start),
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

fc_layer #(
    .INPUT_SIZE  (128),
    .OUTPUT_SIZE (64),
    .W_DEPTH     (13),
    .B_DEPTH     (6)
) layer1 (
    .clk          (clk),
    .rst          (rst),
    .start        (l0_done),
    .inputs_flat  (l0_relu_8b_flat),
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

fc_layer #(
    .INPUT_SIZE  (64),
    .OUTPUT_SIZE (10),
    .W_DEPTH     (10),
    .B_DEPTH     (4)
) layer2 (
    .clk          (clk),
    .rst          (rst),
    .start        (l1_done),
    .inputs_flat  (l1_relu_8b_flat),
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

assign done = l2_done;
endmodule