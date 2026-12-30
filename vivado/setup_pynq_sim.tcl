# Setup PYNQ-style simulation in Vivado
add_files -fileset sim_1 -norecurse "NN_KV260_proj/NN_KV260.srcs/sim_1/new/NN_sim.v" "NN_KV260_proj/NN_KV260.srcs/sim_1/new/NN_tb_new.v"
set_property top NN_tb_new [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
set_property -name {xsim.simulate.runtime} -value {all} -objects [get_filesets sim_1]
update_compile_order -fileset sim_1

puts "=========================================================="
puts "🎉 Simulation Top is now set to: [get_property top [get_filesets sim_1]]"
puts "🎉 Simulation default runtime is now: ALL (runs to completion)"
puts "=========================================================="
