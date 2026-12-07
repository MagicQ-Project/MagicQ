foreach(app charge_mode classics diffusion ising mixed_prefix mpemba mps_magic noisy_witness
            onset onset_check replica_ising shallow_magic tn_control)
  add_executable(magicq_${app} ${app}.cpp)
  target_link_libraries(magicq_${app} PRIVATE MagicQ::magicq)
endforeach()
