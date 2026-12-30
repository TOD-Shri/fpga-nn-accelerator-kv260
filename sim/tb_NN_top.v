`timescale 1ns / 1ps

module tb_NN_top;

    // Clock and Reset
    reg clk;
    reg rst_n;

    // AXI-Lite signals
    reg  [11:0] s_axi_awaddr;
    reg         s_axi_awvalid;
    wire        s_axi_awready;

    reg  [31:0] s_axi_wdata;
    reg  [3:0]  s_axi_wstrb;
    reg         s_axi_wvalid;
    wire        s_axi_wready;

    wire [1:0]  s_axi_bresp;
    wire        s_axi_bvalid;
    reg         s_axi_bready;

    reg  [11:0] s_axi_araddr;
    reg         s_axi_arvalid;
    wire        s_axi_arready;

    wire [31:0] s_axi_rdata;
    wire [1:0]  s_axi_rresp;
    wire        s_axi_rvalid;
    reg         s_axi_rready;

    // User-requested comparison signals (Visible in Waveform!)
    reg [3:0] true_digit;
    reg [3:0] predicted_digit;
    reg       prediction_match;
    reg       inference_active;

    // Instantiate Device Under Test (DUT)
    NN_top uut (
        .S_AXI_ACLK    (clk),
        .S_AXI_ARESETN (rst_n),
        .S_AXI_AWADDR  (s_axi_awaddr),
        .S_AXI_AWVALID (s_axi_awvalid),
        .S_AXI_AWREADY (s_axi_awready),
        .S_AXI_WDATA   (s_axi_wdata),
        .S_AXI_WSTRB   (s_axi_wstrb),
        .S_AXI_WVALID  (s_axi_wvalid),
        .S_AXI_WREADY  (s_axi_wready),
        .S_AXI_BRESP   (s_axi_bresp),
        .S_AXI_BVALID  (s_axi_bvalid),
        .S_AXI_BREADY  (s_axi_bready),
        .S_AXI_ARADDR  (s_axi_araddr),
        .S_AXI_ARVALID (s_axi_arvalid),
        .S_AXI_ARREADY (s_axi_arready),
        .S_AXI_RDATA   (s_axi_rdata),
        .S_AXI_RRESP   (s_axi_rresp),
        .S_AXI_RVALID  (s_axi_rvalid),
        .S_AXI_RREADY  (s_axi_rready)
    );

    // 100 MHz clock (10 ns period)
    always #5 clk = ~clk;

    // AXI-Lite Write Task
    task axi_write(input [11:0] addr, input [31:0] data);
    begin
        @(posedge clk);
        s_axi_awaddr  <= addr;
        s_axi_awvalid <= 1'b1;
        s_axi_wdata   <= data;
        s_axi_wstrb   <= 4'hF;
        s_axi_wvalid  <= 1'b1;
        s_axi_bready  <= 1'b1;

        fork
            begin
                wait(s_axi_awready);
                @(posedge clk);
                s_axi_awvalid <= 1'b0;
            end
            begin
                wait(s_axi_wready);
                @(posedge clk);
                s_axi_wvalid <= 1'b0;
            end
        join

        wait(s_axi_bvalid);
        @(posedge clk);
        s_axi_bready <= 1'b0;
    end
    endtask

    // AXI-Lite Read Task
    task axi_read(input [11:0] addr, output [31:0] data);
    begin
        @(posedge clk);
        s_axi_araddr  <= addr;
        s_axi_arvalid <= 1'b1;
        s_axi_rready  <= 1'b1;

        wait(s_axi_arready);
        @(posedge clk);
        s_axi_arvalid <= 1'b0;

        wait(s_axi_rvalid);
        data = s_axi_rdata;
        @(posedge clk);
        s_axi_rready <= 1'b0;
    end
    endtask

    // Test runner task for a single digit image
    task run_test_digit(
        input [8*64-1:0] filename,
        input [3:0]      expected_digit
    );
        reg [7:0] img_pixels [0:783];
        integer p;
        reg [31:0] rdata_val;
        reg done_detected;
        time t_start, t_end;
    begin
        true_digit       = expected_digit;
        predicted_digit  = 4'hX;
        prediction_match = 1'b0;
        inference_active = 1'b0;
        done_detected    = 1'b0;

        $display("--------------------------------------------------");
        $display("[%0t ns] Loading test image: %0s (True Digit = %0d)", $time, filename, expected_digit);
        $readmemh(filename, img_pixels);

        // 1. Transfer 784 pixels over AXI-Lite
        for (p = 0; p < 784; p = p + 1) begin
            axi_write(p * 4, {24'd0, img_pixels[p]});
        end
        $display("[%0t ns] 784 pixels written over AXI4-Lite.", $time);

        // 2. Trigger inference
        inference_active = 1'b1;
        t_start = $time;
        axi_write(12'hC40, 32'd1); // start_request = 1
        axi_write(12'hC40, 32'd0); // clear start_request

        // 3. Poll done register (Word offset 786 = 0xC48)
        while (!done_detected) begin
            #500;
            axi_read(12'hC48, rdata_val);
            if (rdata_val[0] == 1'b1) begin
                done_detected = 1'b1;
            end
        end
        t_end = $time;
        inference_active = 1'b0;

        // 4. Read predicted digit (Word offset 785 = 0xC44)
        axi_read(12'hC44, rdata_val);
        predicted_digit  = rdata_val[3:0];
        prediction_match = (predicted_digit == true_digit);

        $display("==================================================");
        $display("   🎯 INFERENCE RESULT");
        $display("--------------------------------------------------");
        $display("   True Digit:      %0d", true_digit);
        $display("   Predicted Digit: %0d", predicted_digit);
        if (prediction_match) begin
            $display("   Match Status:    ✅ PASS (CORRECT!)");
        end else begin
            $display("   Match Status:    ❌ MISMATCH");
        end
        $display("   Compute Time:    %0t ns", (t_end - t_start));
        $display("==================================================\n");

        #200;
    end
    endtask

    initial begin
        $display("==================================================");
        $display("   Starting RTL Simulation of Kria MNIST Accelerator");
        $display("==================================================");

        // Initialize signals
        clk              = 0;
        rst_n            = 0;
        s_axi_awaddr     = 0;
        s_axi_awvalid    = 0;
        s_axi_wdata      = 0;
        s_axi_wstrb      = 0;
        s_axi_wvalid     = 0;
        s_axi_bready     = 0;
        s_axi_araddr     = 0;
        s_axi_arvalid    = 0;
        s_axi_rready     = 0;
        true_digit       = 4'hX;
        predicted_digit  = 4'hX;
        prediction_match = 1'b0;
        inference_active = 1'b0;

        // Power-on reset sequence
        #50;
        rst_n = 1;
        #50;
        $display("[%0t ns] Reset released.", $time);

        // Test Digit 6
        run_test_digit("test_pixels_digit6.mem", 4'd6);

        // Test Digit 0
        run_test_digit("test_pixels_digit0.mem", 4'd0);

        // Test Digit 1
        run_test_digit("test_pixels_digit1.mem", 4'd1);

        // Test Digit 2
        run_test_digit("test_pixels_digit2.mem", 4'd2);

        $display("All tests finished!");
        #100;
        $finish;
    end

endmodule
