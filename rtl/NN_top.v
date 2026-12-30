module NN_top #(
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 12
)
(
    input  wire                              S_AXI_ACLK,
    input  wire                              S_AXI_ARESETN,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_AWADDR,
    input  wire                              S_AXI_AWVALID,
    output wire                              S_AXI_AWREADY,

    input  wire [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_WDATA,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1:0] S_AXI_WSTRB,
    input  wire                              S_AXI_WVALID,
    output wire                              S_AXI_WREADY,

    output wire [1:0]                        S_AXI_BRESP,
    output wire                              S_AXI_BVALID,
    input  wire                              S_AXI_BREADY,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_ARADDR,
    input  wire                              S_AXI_ARVALID,
    output reg                               S_AXI_ARREADY,

    output reg  [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_RDATA,
    output reg  [1:0]                        S_AXI_RRESP,
    output reg                               S_AXI_RVALID,
    input  wire                              S_AXI_RREADY
);

reg signed [7:0] pixel_mem [0:783];
wire [3:0]       nn_predicted_digit;
wire             nn_done;

reg [31:0] start_pulse_count;
integer i;

reg start_request;
reg nn_start;
reg start_request_prev;
reg done_latch;

// Debug tracking registers
reg [11:0] last_write_addr;
reg [31:0] last_write_data;
reg [31:0] write_count;

(* keep = "true" *) reg [7:0] debug_pix0;
(* keep = "true" *) reg [7:0] debug_pix100;
always @(posedge S_AXI_ACLK) begin
    debug_pix0   <= pixel_mem[0];
    debug_pix100 <= pixel_mem[100];
end

// Pulse generation for nn_start on rising edge of start_request
always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN) begin
        nn_start           <= 1'b0;
        start_request_prev <= 1'b0;
    end
    else begin
        start_request_prev <= start_request;
        nn_start           <= start_request & ~start_request_prev;
    end
end

// Sticky done latch
always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN)
        done_latch <= 1'b0;
    else if (nn_start)
        done_latch <= 1'b0;
    else if (nn_done)
        done_latch <= 1'b1;
end

wire [784*8-1:0] pixel_in_flat;
genvar gi;
generate
    for (gi = 0; gi < 784; gi = gi + 1) begin : flatten_pixels
        assign pixel_in_flat[gi*8 +: 8] = pixel_mem[gi];
    end
endgenerate

NN nn_inst (
    .clk             (S_AXI_ACLK),
    .rst             (~S_AXI_ARESETN),
    .start           (nn_start),
    .pixel_in_flat   (pixel_in_flat),
    .predicted_digit (nn_predicted_digit),
    .done            (nn_done)
);

always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN)
        start_pulse_count <= 32'd0;
    else if (nn_start)
        start_pulse_count <= start_pulse_count + 32'd1;
end

// ---------------------------------------------------------------------------
// Standard AMBA AXI4-Lite Write Channels (AW, W, B)
// ---------------------------------------------------------------------------
reg [C_S_AXI_ADDR_WIDTH-1:0] axi_awaddr;
reg                          axi_awready;
reg                          axi_wready;
reg [1:0]                    axi_bresp;
reg                          axi_bvalid;
reg                          aw_done;
reg                          w_done;
reg [C_S_AXI_DATA_WIDTH-1:0] latched_wdata;

assign S_AXI_AWREADY = axi_awready;
assign S_AXI_WREADY  = axi_wready;
assign S_AXI_BRESP   = axi_bresp;
assign S_AXI_BVALID  = axi_bvalid;

// AW handshake logic
always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN) begin
        axi_awready <= 1'b0;
        aw_done     <= 1'b0;
        axi_awaddr  <= {C_S_AXI_ADDR_WIDTH{1'b0}};
    end
    else begin
        if (axi_bvalid && S_AXI_BREADY) begin
            aw_done <= 1'b0;
        end
        else if (S_AXI_AWVALID && !axi_awready && !aw_done) begin
            axi_awready <= 1'b1;
            axi_awaddr  <= S_AXI_AWADDR;
            aw_done     <= 1'b1;
        end
        else begin
            axi_awready <= 1'b0;
        end
    end
end

// W handshake logic
always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN) begin
        axi_wready    <= 1'b0;
        w_done        <= 1'b0;
        latched_wdata <= {C_S_AXI_DATA_WIDTH{1'b0}};
    end
    else begin
        if (axi_bvalid && S_AXI_BREADY) begin
            w_done <= 1'b0;
        end
        else if (S_AXI_WVALID && !axi_wready && !w_done) begin
            axi_wready    <= 1'b1;
            latched_wdata <= S_AXI_WDATA;
            w_done        <= 1'b1;
        end
        else begin
            axi_wready <= 1'b0;
        end
    end
end

// Commit write when both AW and W have been accepted and BVALID is not yet active
wire write_commit = (aw_done || (S_AXI_AWVALID && axi_awready)) &&
                    (w_done  || (S_AXI_WVALID  && axi_wready))  &&
                    !axi_bvalid;

always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN) begin
        axi_bvalid <= 1'b0;
        axi_bresp  <= 2'b00;
    end
    else begin
        if (write_commit) begin
            axi_bvalid <= 1'b1;
            axi_bresp  <= 2'b00;
        end
        else if (S_AXI_BREADY && axi_bvalid) begin
            axi_bvalid <= 1'b0;
        end
    end
end

wire [C_S_AXI_ADDR_WIDTH-1:0] current_write_addr = aw_done ? axi_awaddr : S_AXI_AWADDR;
wire [C_S_AXI_DATA_WIDTH-1:0] current_write_data = w_done  ? latched_wdata : S_AXI_WDATA;

// Register write execution
always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN) begin
        start_request   <= 1'b0;
        last_write_addr <= 12'd0;
        last_write_data <= 32'd0;
        write_count     <= 32'd0;
        for (i = 0; i < 784; i = i + 1) begin
            pixel_mem[i] <= 8'sd0;
        end
    end
    else if (write_commit) begin
        last_write_addr <= current_write_addr;
        last_write_data <= current_write_data;
        write_count     <= write_count + 32'd1;

        if (current_write_addr[11:2] < 784) begin
            pixel_mem[current_write_addr[11:2]] <= current_write_data[7:0];
        end
        else if (current_write_addr[11:2] == 784) begin
            start_request <= current_write_data[0];
        end
    end
end

// ---------------------------------------------------------------------------
// Standard AMBA AXI4-Lite Read Channels (AR, R)
// ---------------------------------------------------------------------------
always @(posedge S_AXI_ACLK) begin
    if (!S_AXI_ARESETN) begin
        S_AXI_ARREADY <= 1'b0;
        S_AXI_RVALID  <= 1'b0;
        S_AXI_RRESP   <= 2'b00;
        S_AXI_RDATA   <= 32'd0;
    end
    else begin
        if (S_AXI_ARVALID && !S_AXI_RVALID) begin
            S_AXI_ARREADY <= 1'b1;
            S_AXI_RVALID  <= 1'b1;
            S_AXI_RRESP   <= 2'b00;

            case (S_AXI_ARADDR[11:2])
                785, 800: S_AXI_RDATA <= {28'd0, nn_predicted_digit};
                786, 796: S_AXI_RDATA <= {31'd0, done_latch};
                787:      S_AXI_RDATA <= {31'd0, start_request};
                788:      S_AXI_RDATA <= {24'd0, debug_pix0};
                789:      S_AXI_RDATA <= {24'd0, debug_pix100};
                790:      S_AXI_RDATA <= start_pulse_count;
                791, 808: S_AXI_RDATA <= {20'd0, last_write_addr};
                792, 812: S_AXI_RDATA <= last_write_data;
                793, 804: S_AXI_RDATA <= write_count;
                default: begin
                    if (S_AXI_ARADDR[11:2] < 784)
                        S_AXI_RDATA <= {24'd0, pixel_mem[S_AXI_ARADDR[11:2]]};
                    else
                        S_AXI_RDATA <= 32'd0;
                end
            endcase
        end
        else begin
            S_AXI_ARREADY <= 1'b0;
        end

        if (S_AXI_RVALID && S_AXI_RREADY) begin
            S_AXI_RVALID <= 1'b0;
        end
    end
end

endmodule