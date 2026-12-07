foreach(topic circuits encoded_magic ensemble ground_state ising_dmrg kraus mixed model
              noise_scan noisy_ensemble open_systems pauli_field pauli_magic quench
              resources states tensor_networks)
  add_executable(magicq_${topic} ${topic}.cpp)
  target_link_libraries(magicq_${topic} PRIVATE MagicQ::magicq)
  if(BUILD_TESTING)
    add_test(NAME example_${topic} COMMAND magicq_${topic})
  endif()
endforeach()

foreach(lesson block_witness charge_blocks circuits cpu density entanglement filtered_witness
               first magic mixed_bell mixedmagic mpo mps noise qutrit_mana sampled_witness
               states xor_trace)
  add_executable(magicq_lesson_${lesson} tutorials/${lesson}.cpp)
  target_link_libraries(magicq_lesson_${lesson} PRIVATE MagicQ::magicq)
  if(BUILD_TESTING)
    add_test(NAME lesson_${lesson} COMMAND magicq_lesson_${lesson})
  endif()
endforeach()
