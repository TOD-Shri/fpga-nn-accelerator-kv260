// ============================================================
// mac_unit.v - Multiply-Accumulate Unit
// 2-stage pipeline: multiply (stage 1), accumulate (stage 2)
// ============================================================

module mac_unit (
    input                     clk,
    input                     rst,
    input  signed [7:0]       weight,
    input  signed [7:0]       pixel,
    input                     valid,
    output reg signed [31:0] acc
);

reg signed [15:0] product_reg;
reg               valid_reg;

always @(posedge clk) begin
    if (rst) begin
        product_reg <= 16'sd0;
        valid_reg   <= 1'b0;
    end
    else begin
        product_reg <= weight * pixel;
        valid_reg   <= valid;
    end
end

always @(posedge clk) begin
    if (rst)
        acc <= 32'sd0;
    else if (valid_reg)
        acc <= acc + {{16{product_reg[15]}}, product_reg};
end

endmodule