target_include_directories(magicq PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_sources(magicq PRIVATE
  circuits/circuit.cpp
  core/linalg.cpp
  magic/bell.cpp
  magic/entropies.cpp
  magic/fourth_moment.cpp
  magic/moments.cpp
  magic/pauli.cpp
  magic/qutrit.cpp
  magic/robustness.cpp
  magic/sampling.cpp
  magic/witnesses.cpp
  models/edge_replica.cpp
  models/four_replica.cpp
  models/gaussian_ising.cpp
  parallel/tuning.cpp
  parallel/workers.cpp
  states/evolution.cpp
  states/pauli_density.cpp
  states/states.cpp
  tensor_networks/asymmetry.cpp
  tensor_networks/unit_cell.cpp
  tensor_networks/ctm.cpp
  tensor_networks/ctm_observable.cpp
  tensor_networks/full_update.cpp
  tensor_networks/chain.cpp
  tensor_networks/charge.cpp
  tensor_networks/sector_sweep.cpp
  tensor_networks/corners.cpp
  tensor_networks/grid_time.cpp
  tensor_networks/dmrg.cpp
  tensor_networks/mpo.cpp
  tensor_networks/mps.cpp
  tensor_networks/peps.cpp
  tensor_networks/replicas.cpp
  tensor_networks/sampling.cpp
  tensor_networks/sweep.cpp
  tensor_networks/time_evolution.cpp
)

option(MAGICQ_USE_BLAS "Use Apple Accelerate for tensor sweep products on macOS" ${APPLE})
if(APPLE AND MAGICQ_USE_BLAS)
  target_compile_definitions(magicq PRIVATE MAGICQ_ACCELERATE_SWEEPS)
  target_link_libraries(magicq PRIVATE "-framework Accelerate")
endif()
