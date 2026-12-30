open_project NN_KV260_proj/NN_KV260.xpr

puts "=========================================================="
puts "🚀 STEP 1: CONFIGURE PS MAXIGP2 TO 128-BIT"
puts "=========================================================="
open_bd_design [get_files design_1.bd]

set ps [get_bd_cells zynq_ultra_ps_e_0]
set_property CONFIG.PSU__MAXIGP2__DATA_WIDTH {128} $ps

puts "Validating Block Design..."
validate_bd_design

puts "Saving Block Design..."
save_bd_design

puts "Generating output products for design_1..."
generate_target all [get_files design_1.bd]

puts "=========================================================="
puts "🚀 STEP 2: RESET AND LAUNCH IP SYNTHESIS (SEQUENTIAL)"
puts "=========================================================="
set ip_runs {design_1_zynq_ultra_ps_e_0_0_synth_1 design_1_axi_smc_0_synth_1 design_1_NN_top_0_0_synth_1}
foreach run $ip_runs {
    if {[get_runs $run -quiet] ne ""} {
        puts "Resetting $run..."
        reset_run $run
    }
}

foreach run $ip_runs {
    puts "----------------------------------------------------------"
    puts "⚙️ Synthesizing $run..."
    puts "----------------------------------------------------------"
    launch_runs $run -jobs 4
    wait_on_run $run
    if {[get_property PROGRESS [get_runs $run]] ne "100%"} {
        error "IP synthesis failed for $run! Check $run/runme.log"
    }
    puts "✅ $run finished successfully!"
}

puts "=========================================================="
puts "🚀 STEP 3: TOP-LEVEL SYNTHESIS (synth_1)"
puts "=========================================================="
if {[get_runs synth_1 -quiet] ne ""} {
    reset_run synth_1
}
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
    error "Top-level synthesis failed! Check synth_1/runme.log"
}
puts "✅ synth_1 finished successfully!"

puts "=========================================================="
puts "🚀 STEP 4: IMPLEMENTATION & BITSTREAM (impl_1)"
puts "=========================================================="
if {[get_runs impl_1 -quiet] ne ""} {
    reset_run impl_1
}
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "Implementation failed! Check impl_1/runme.log"
}
puts "✅ impl_1 finished successfully!"

puts "=========================================================="
puts "🚀 STEP 5: PACKAGING BITSTREAM FOR KRIA"
puts "=========================================================="
file copy -force "NN_KV260_proj/NN_KV260.runs/impl_1/design_1_wrapper.bit" "kria_mnist.bit"
set bootgen_cmd [expr {[info exists ::env(XILINX_VIVADO)] ? "$::env(XILINX_VIVADO)/bin/bootgen" : "bootgen"}]
exec $bootgen_cmd -image "kria_mnist.bif" -arch zynqmp -process_bitstream bin -w -o "kria_mnist.bit.bin"
file copy -force "kria_mnist.bit.bin" "kria_mnist_deployment/kria_mnist.bit.bin"

puts "=========================================================="
puts "🎉 SUCCESS: kria_mnist.bit.bin generated with 128-bit bus!"
puts "=========================================================="
close_project
