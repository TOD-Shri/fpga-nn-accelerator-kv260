# Vivado TCL build script for MNIST Accelerator on Kria KV260
# Target Part: xck26-sfvc784-2LV-c (Kria KV260 SOM)
# Uses paths strictly WITHOUT spaces to prevent Vivado IP flow errors

set proj_name "NN_KV260"
set repo_root [file normalize [file join [file dirname [info script]] ".."]]
set proj_dir  "$repo_root/vivado/NN_KV260_proj"
set coe_dir   "$repo_root/weights/coe"
set src_dir   "$repo_root/rtl"

puts "=== 1. Creating Clean Vivado Project for Kria KV260 ==="
create_project -force $proj_name $proj_dir -part xck26-sfvc784-2LV-c

# Set board if available
catch {
    set_property board_part xilinx.com:kv260_som:part0:1.4 [current_project]
}

# 2. Add HDL Source Files
puts "=== 2. Adding RTL Sources ==="
add_files -fileset sources_1 [list \
    "$src_dir/argmax.v" \
    "$src_dir/fc_layer.v" \
    "$src_dir/mac_unit.v" \
    "$src_dir/relu.v" \
    "$src_dir/NN.v" \
    "$src_dir/NN_top.v" \
]
update_compile_order -fileset sources_1

# 3. Generate BRAM IPs with COE files
puts "=== 3. Creating BRAM IPs ==="

# blk_mem_gen_0: Layer 0 Biases (32-bit x 128)
create_ip -name blk_mem_gen -vendor xilinx.com -library ip -module_name blk_mem_gen_0
set_property -dict [list \
    CONFIG.Memory_Type {Single_Port_ROM} \
    CONFIG.Write_Width_A {32} \
    CONFIG.Write_Depth_A {128} \
    CONFIG.Read_Width_A {32} \
    CONFIG.Enable_A {Always_Enabled} \
    CONFIG.Load_Init_File {true} \
    CONFIG.Coe_File "$coe_dir/layer0_biases2.coe" \
    CONFIG.Register_PortA_Output_of_Memory_Primitives {false} \
] [get_ips blk_mem_gen_0]
generate_target all [get_ips blk_mem_gen_0]

# blk_mem_gen_1: Layer 0 Weights (8-bit x 100352)
create_ip -name blk_mem_gen -vendor xilinx.com -library ip -module_name blk_mem_gen_1
set_property -dict [list \
    CONFIG.Memory_Type {Single_Port_ROM} \
    CONFIG.Write_Width_A {8} \
    CONFIG.Write_Depth_A {100352} \
    CONFIG.Read_Width_A {8} \
    CONFIG.Enable_A {Always_Enabled} \
    CONFIG.Load_Init_File {true} \
    CONFIG.Coe_File "$coe_dir/layer0_weights2.coe" \
    CONFIG.Register_PortA_Output_of_Memory_Primitives {false} \
] [get_ips blk_mem_gen_1]
generate_target all [get_ips blk_mem_gen_1]

# blk_mem_gen_2: Layer 1 Biases (32-bit x 64)
create_ip -name blk_mem_gen -vendor xilinx.com -library ip -module_name blk_mem_gen_2
set_property -dict [list \
    CONFIG.Memory_Type {Single_Port_ROM} \
    CONFIG.Write_Width_A {32} \
    CONFIG.Write_Depth_A {64} \
    CONFIG.Read_Width_A {32} \
    CONFIG.Enable_A {Always_Enabled} \
    CONFIG.Load_Init_File {true} \
    CONFIG.Coe_File "$coe_dir/layer1_biases2.coe" \
    CONFIG.Register_PortA_Output_of_Memory_Primitives {false} \
] [get_ips blk_mem_gen_2]
generate_target all [get_ips blk_mem_gen_2]

# blk_mem_gen_3: Layer 1 Weights (8-bit x 8192)
create_ip -name blk_mem_gen -vendor xilinx.com -library ip -module_name blk_mem_gen_3
set_property -dict [list \
    CONFIG.Memory_Type {Single_Port_ROM} \
    CONFIG.Write_Width_A {8} \
    CONFIG.Write_Depth_A {8192} \
    CONFIG.Read_Width_A {8} \
    CONFIG.Enable_A {Always_Enabled} \
    CONFIG.Load_Init_File {true} \
    CONFIG.Coe_File "$coe_dir/layer1_weights2.coe" \
    CONFIG.Register_PortA_Output_of_Memory_Primitives {false} \
] [get_ips blk_mem_gen_3]
generate_target all [get_ips blk_mem_gen_3]

# blk_mem_gen_4: Layer 2 Biases (32-bit x 10)
create_ip -name blk_mem_gen -vendor xilinx.com -library ip -module_name blk_mem_gen_4
set_property -dict [list \
    CONFIG.Memory_Type {Single_Port_ROM} \
    CONFIG.Write_Width_A {32} \
    CONFIG.Write_Depth_A {10} \
    CONFIG.Read_Width_A {32} \
    CONFIG.Enable_A {Always_Enabled} \
    CONFIG.Load_Init_File {true} \
    CONFIG.Coe_File "$coe_dir/layer2_biases2.coe" \
    CONFIG.Register_PortA_Output_of_Memory_Primitives {false} \
] [get_ips blk_mem_gen_4]
generate_target all [get_ips blk_mem_gen_4]

# blk_mem_gen_5: Layer 2 Weights (8-bit x 640)
create_ip -name blk_mem_gen -vendor xilinx.com -library ip -module_name blk_mem_gen_5
set_property -dict [list \
    CONFIG.Memory_Type {Single_Port_ROM} \
    CONFIG.Write_Width_A {8} \
    CONFIG.Write_Depth_A {640} \
    CONFIG.Read_Width_A {8} \
    CONFIG.Enable_A {Always_Enabled} \
    CONFIG.Load_Init_File {true} \
    CONFIG.Coe_File "$coe_dir/layer2_weights2.coe" \
    CONFIG.Register_PortA_Output_of_Memory_Primitives {false} \
] [get_ips blk_mem_gen_5]
generate_target all [get_ips blk_mem_gen_5]

# 4. Create Block Design
puts "=== 4. Creating Block Design with Zynq UltraScale+ MPSoC ==="
create_bd_design "design_1"

# Add Zynq UltraScale+ MPSoC
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]

# Configure Zynq UltraScale+ PS:
# Disable unused FPD AXI masters to prevent unconnected port/clock errors
# Enable M_AXI_HPM0_LPD (GP2) for 32-bit register MMIO @ 0x80000000
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {0} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {1} \
] [get_bd_cells zynq_ultra_ps_e_0]

# Add NN_top RTL module to BD
create_bd_cell -type module -reference NN_top NN_top_0

# Run Connection Automation to connect AXI SmartConnect, Clock, and Reset
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Master "/zynq_ultra_ps_e_0/M_AXI_HPM0_LPD" \
    Clk "Auto" \
}  [get_bd_intf_pins NN_top_0/S_AXI]

# Ensure maxihpm0_lpd_aclk is connected to pl_clk0
catch {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_lpd_aclk]
}

# Regenerate and validate BD layout
regenerate_bd_layout
validate_bd_design
save_bd_design

# 5. Create HDL Wrapper
set bd_file [get_files design_1.bd]
make_wrapper -files $bd_file -top
add_files -norecurse "$proj_dir/$proj_name.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v"
update_compile_order -fileset sources_1
set_property top design_1_wrapper [current_fileset]

puts "=========================================================="
puts "🎉 Kria KV260 Project & Block Design built successfully!"
puts "Project location: $proj_dir"
puts "=========================================================="

# 6. Launch Synthesis, Implementation, and Generate Bitstream
puts "=== 6. Launching Synthesis and Implementation to generate Bitstream ==="
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] eq "100%"} {
    puts "=========================================================="
    puts "🎉 Bitstream generated successfully!"
    file copy -force "$proj_dir/$proj_name.runs/impl_1/design_1_wrapper.bit" "$repo_root/vivado/kria_mnist.bit"
    catch {
        write_hw_platform -fixed -include_bit -force -file "$repo_root/vivado/kria_mnist.xsa"
    }
    puts "Bitstream saved at: $repo_root/vivado/kria_mnist.bit"
    puts "=========================================================="
} else {
    puts "ERROR: Implementation failed. Check run logs."
}

