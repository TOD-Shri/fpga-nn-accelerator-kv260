`timescale 1ns/1ps

module tb_axi_test;
    reg clk;
    reg rst_n;

    reg [11:0] awaddr;
    reg        awvalid;
    wire       awready;

    reg [31:0] wdata;
    reg [3:0]  wstrb;
    reg        wvalid;
    wire       wready;

    wire [1:0] bresp;
    wire       bvalid;
    reg        bready;

    reg [11:0] araddr;
    reg        arvalid;
    wire       arready;

    wire [31:0] rdata;
    wire [1:0]  rresp;
    wire        rvalid;
    reg         rready;

    NN_top uut (
        .S_AXI_ACLK(clk),
        .S_AXI_ARESETN(rst_n),
        .S_AXI_AWADDR(awaddr),
        .S_AXI_AWVALID(awvalid),
        .S_AXI_AWREADY(awready),
        .S_AXI_WDATA(wdata),
        .S_AXI_WSTRB(wstrb),
        .S_AXI_WVALID(wvalid),
        .S_AXI_WREADY(wready),
        .S_AXI_BRESP(bresp),
        .S_AXI_BVALID(bvalid),
        .S_AXI_BREADY(bready),
        .S_AXI_ARADDR(araddr),
        .S_AXI_ARVALID(arvalid),
        .S_AXI_ARREADY(arready),
        .S_AXI_RDATA(rdata),
        .S_AXI_RRESP(rresp),
        .S_AXI_RVALID(rvalid),
        .S_AXI_RREADY(rready)
    );

    always #5 clk = ~clk; // 100MHz

    // Case A: AW arrives first, W arrives later
    task axi_write_aw_first(input [11:0] addr, input [31:0] data);
    begin
        @(posedge clk);
        awaddr  <= addr;
        awvalid <= 1'b1;
        wait(awready);
        @(posedge clk);
        awvalid <= 1'b0;

        repeat(3) @(posedge clk);

        wdata   <= data;
        wstrb   <= 4'hF;
        wvalid  <= 1'b1;
        wait(wready);
        @(posedge clk);
        wvalid  <= 1'b0;

        repeat(2) @(posedge clk);
        bready <= 1'b1;
        wait(bvalid);
        @(posedge clk);
        bready <= 1'b0;
        @(posedge clk);
        $display("[WRITE AW-FIRST DONE] Addr=0x%03X, Data=0x%08X", addr, data);
    end
    endtask

    // Case B: W arrives first, AW arrives later
    task axi_write_w_first(input [11:0] addr, input [31:0] data);
    begin
        @(posedge clk);
        wdata   <= data;
        wstrb   <= 4'hF;
        wvalid  <= 1'b1;
        wait(wready);
        @(posedge clk);
        wvalid  <= 1'b0;

        repeat(3) @(posedge clk);

        awaddr  <= addr;
        awvalid <= 1'b1;
        wait(awready);
        @(posedge clk);
        awvalid <= 1'b0;

        repeat(2) @(posedge clk);
        bready <= 1'b1;
        wait(bvalid);
        @(posedge clk);
        bready <= 1'b0;
        @(posedge clk);
        $display("[WRITE W-FIRST DONE]  Addr=0x%03X, Data=0x%08X", addr, data);
    end
    endtask

    task axi_read(input [11:0] addr);
    begin
        @(posedge clk);
        araddr  <= addr;
        arvalid <= 1'b1;
        rready  <= 1'b1;

        wait(arready);
        @(posedge clk);
        arvalid <= 1'b0;

        wait(rvalid);
        @(posedge clk);
        rready <= 1'b0;
        $display("[READ DONE]  Addr=0x%03X -> Data=0x%08X", addr, rdata);
    end
    endtask

    initial begin
        clk = 0;
        rst_n = 0;
        awaddr = 0; awvalid = 0;
        wdata = 0; wstrb = 0; wvalid = 0;
        bready = 0;
        araddr = 0; arvalid = 0;
        rready = 0;

        #30;
        rst_n = 1;
        #20;

        $display("--- Test Case A: AW first, then W ---");
        axi_write_aw_first(12'h190, 32'h19); // Write 0x19 to Word 100
        axi_read(12'hC54); // Reg 789: pixel 100 loopback

        $display("--- Test Case B: W first, then AW ---");
        axi_write_w_first(12'hC40, 32'h1); // Write 1 to Word 784
        axi_read(12'hC4C); // Reg 787: start_req
        axi_read(12'hC58); // Reg 790: pulses

        $display("--- Test Case C: Simultaneous AW+W with bready=1 (auto_pc behavior) ---");
        bready <= 1'b1; // Tied high as in interconnect!
        @(posedge clk);
        awaddr <= 12'h000;
        awvalid <= 1'b1;
        wdata <= 32'hAA;
        wstrb <= 4'hF;
        wvalid <= 1'b1;
        fork
            begin
                wait(awready);
                @(posedge clk);
                awvalid <= 1'b0;
            end
            begin
                wait(wready);
                @(posedge clk);
                wvalid <= 1'b0;
            end
        join
        wait(bvalid);
        @(posedge clk);
        $display("--- Test Case D: Write to Word 4 (0x010) ---");
        bready <= 1'b1;
        @(posedge clk);
        awaddr <= 12'h010;
        awvalid <= 1'b1;
        wdata <= 32'hAA000004;
        wstrb <= 4'hF;
        wvalid <= 1'b1;
        fork
            begin
                wait(awready);
                @(posedge clk);
                awvalid <= 1'b0;
            end
            begin
                wait(wready);
                @(posedge clk);
                wvalid <= 1'b0;
            end
        join
        wait(bvalid);
        @(posedge clk);
        $display("[WRITE WORD 4 DONE] Addr=0x010, Data=0xAA000004");
        axi_read(12'hC5C); // Reg 791: last write addr
        axi_read(12'hC60); // Reg 792: last write data

        $display("--- Test Case E: Write to Word 1 (0x004) ---");
        bready <= 1'b1;
        @(posedge clk);
        awaddr <= 12'h004;
        awvalid <= 1'b1;
        wdata <= 32'h11223344;
        wstrb <= 4'hF;
        wvalid <= 1'b1;
        fork
            begin
                wait(awready);
                @(posedge clk);
                awvalid <= 1'b0;
            end
            begin
                wait(wready);
                @(posedge clk);
                wvalid <= 1'b0;
            end
        join
        wait(bvalid);
        @(posedge clk);
        $display("[WRITE WORD 1 DONE] Addr=0x004, Data=0x11223344");
        axi_read(12'hC5C); // Reg 791: last write addr
        axi_read(12'hC60); // Reg 792: last write data

        #50;
        $finish;
    end
endmodule
