// ============================================================
// relu.v - ReLU Activation Function
// ============================================================

module relu #(
    parameter SIZE = 128
)(
    input  signed [SIZE*32-1:0] in_flat,
    output signed [SIZE*32-1:0] out_flat
);

genvar i;
generate
    for (i = 0; i < SIZE; i = i + 1) begin : relu_loop
        wire signed [31:0] val;
        assign val = in_flat[i*32 +: 32];
        assign out_flat[i*32 +: 32] = (val[31] == 1'b1) ? 32'd0 : val;
    end
endgenerate

endmodule

