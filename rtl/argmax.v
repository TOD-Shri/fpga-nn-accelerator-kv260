// ============================================================
// argmax.v - Find highest score among 10 outputs
// ============================================================

module argmax  (
    input  signed [10*32-1:0] scores_flat,
    output reg [3:0]          predicted_digit
);

wire signed [31:0] score [0:9];

genvar g;
generate
    for (g = 0; g < 10; g = g + 1) begin : extract
        assign score[g] = scores_flat[g*32 +: 32];
    end
endgenerate

integer i;
reg signed [31:0] max_val;

always @(*) begin
    max_val         = score[0];
    predicted_digit = 4'd0;
    for (i = 1; i < 10; i = i + 1) begin
        if (score[i] > max_val) begin
            max_val         = score[i];
            predicted_digit = i[3:0];
        end
    end
end

endmodule