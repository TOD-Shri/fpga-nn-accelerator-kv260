// ============================================================
// fc_layer.v - Fully Connected Layer
// - outputs_flat cleared on reset
// - done is a guaranteed single-cycle pulse
// - start latched internally (safe for single-cycle pulses)
// - FIX: RD_BUF state added so BRAM address has a full cycle to
//        settle before w_data is captured (BRAM has 1-cycle
//        registered read latency; the old RD_ADDR->RD_WAIT->
//        COMPUTE->RD_WAIT loop captured w_data ONE CYCLE TOO
//        EARLY, effectively reading weight[i-1] against pixel[i]
//        for every term in every layer)
// ============================================================

module fc_layer #(
    parameter INPUT_SIZE  = 784,
    parameter OUTPUT_SIZE = 128,
    parameter W_DEPTH     = 17,
    parameter B_DEPTH     = 7
)(
    input                              clk,
    input                              rst,
    input                              start,

    input  signed [INPUT_SIZE*8-1:0]   inputs_flat,

    output reg [W_DEPTH-1:0]           w_addr,
    input  signed [7:0]                w_data,

    output reg [B_DEPTH-1:0]           b_addr,
    input  signed [31:0]               b_data,

    output reg [OUTPUT_SIZE*32-1:0]    outputs_flat,
    output reg                         done
);

reg  signed [7:0]  mac_weight;
reg  signed [7:0]  mac_pixel;
reg                mac_valid;
reg                mac_rst;
wire signed [31:0] mac_acc;

mac_unit u_mac (
    .clk    (clk),
    .rst    (mac_rst),
    .weight (mac_weight),
    .pixel  (mac_pixel),
    .valid  (mac_valid),
    .acc    (mac_acc)
);

localparam IDLE    = 4'd0;
localparam RST_MAC = 4'd1;
localparam RD_ADDR = 4'd2;
localparam RD_BUF  = 4'd3;   // NEW: lets BRAM latch the address for 1 full cycle
localparam RD_WAIT = 4'd4;   // captures data AND issues next address
localparam DRAIN   = 4'd5;
localparam SAVE    = 4'd6;
localparam FINISH  = 4'd7;

reg [3:0]        state;      // widened from [2:0] to [3:0] for the extra state
reg [15:0]       neuron_idx;
reg [15:0]       input_idx;
reg [1:0]        drain_cnt;
reg signed [31:0] bias_saved;

// Latch start pulse so single-cycle pulses are never missed
reg start_latch;

wire signed [7:0] current_pixel;
assign current_pixel = inputs_flat[input_idx*8 +: 8];

always @(posedge clk) begin

    if (rst) begin
        state        <= IDLE;
        neuron_idx   <= 0;
        input_idx    <= 0;
        drain_cnt    <= 0;
        done         <= 0;
        mac_rst      <= 1;
        mac_valid    <= 0;
        mac_weight   <= 0;
        mac_pixel    <= 0;
        w_addr       <= 0;
        b_addr       <= 0;
        bias_saved   <= 0;
        start_latch  <= 0;
        outputs_flat <= {(OUTPUT_SIZE*32){1'b0}};
    end

    else begin
        // Capture any start pulse into latch
        if (start)
            start_latch <= 1;

        case (state)

            IDLE: begin
                done      <= 0;
                mac_rst   <= 1;
                mac_valid <= 0;
                if (start_latch) begin
                    start_latch <= 0;   // clear latch
                    neuron_idx  <= 0;
                    input_idx   <= 0;
                    state       <= RST_MAC;
                end
            end

            RST_MAC: begin
                done      <= 0;
                mac_rst   <= 1;
                mac_valid <= 0;
                b_addr    <= neuron_idx[B_DEPTH-1:0];
                state     <= RD_ADDR;
            end

            RD_ADDR: begin
                mac_rst <= 0;
                w_addr  <= neuron_idx * INPUT_SIZE + input_idx;
                state   <= RD_BUF;
            end

            RD_BUF: begin
                // Deliberately idle for one cycle: gives the BRAM time to
                // register w_addr and present the correct w_data on its
                // output port before RD_WAIT samples it.
                mac_valid <= 0;
                state     <= RD_WAIT;
            end

            RD_WAIT: begin
                mac_weight <= w_data;
                mac_pixel  <= current_pixel;
                mac_valid  <= 1;
                bias_saved <= b_data;

                if (input_idx == INPUT_SIZE - 1) begin
                    input_idx <= 0;
                    drain_cnt <= 0;
                    state     <= DRAIN;
                end
                else begin
                    input_idx <= input_idx + 1;
                    w_addr    <= neuron_idx * INPUT_SIZE + input_idx + 1;
                    state     <= RD_BUF;
                end
            end

            DRAIN: begin
                mac_valid <= 0;
                drain_cnt <= drain_cnt + 1;
                if (drain_cnt == 2'd1)
                    state <= SAVE;
            end

            SAVE: begin
                outputs_flat[neuron_idx*32 +: 32] <= mac_acc + $signed(bias_saved);
                if (neuron_idx == OUTPUT_SIZE - 1)
                    state <= FINISH;
                else begin
                    neuron_idx <= neuron_idx + 1;
                    state      <= RST_MAC;
                end
            end

            FINISH: begin
                done  <= 1;
                state <= IDLE;
            end

            default: state <= IDLE;

        endcase
    end
end

endmodule