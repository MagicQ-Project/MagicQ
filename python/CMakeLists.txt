# Python extension module magicq._core (nanobind), its type stubs and the package files.
# Built when MAGICQ_PYTHON is ON, which scikit-build-core selects for wheels.

if(CMAKE_VERSION VERSION_LESS 3.18)
  set(magicq_python_dev Development)
else()
  set(magicq_python_dev Development.Module)
endif()
find_package(Python 3.9 REQUIRED COMPONENTS Interpreter ${magicq_python_dev})
if(NOT nanobind_ROOT)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE magicq_nanobind_found)
  if(NOT magicq_nanobind_found EQUAL 0)
    message(FATAL_ERROR "MAGICQ_PYTHON needs nanobind: pip install nanobind")
  endif()
endif()
find_package(nanobind CONFIG REQUIRED)

# The extension and the package's pure-Python files share one build directory, so the
# stub generator imports magicq._core exactly as an installed wheel would.
set(magicq_package_dir "${CMAKE_CURRENT_BINARY_DIR}/magicq")
file(GLOB magicq_modules CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/magicq"
  "magicq/*.py" "magicq/*.cu" "magicq/py.typed")
foreach(file IN LISTS magicq_modules)
  configure_file(magicq/${file} "${magicq_package_dir}/${file}" COPYONLY)
endforeach()

nanobind_add_module(_core NB_STATIC
  src/module.cpp
  src/states.cpp
  src/measures.cpp
  src/unit_cell.cpp
  src/full_update.cpp
  src/networks.cpp)
target_link_libraries(_core PRIVATE MagicQ::magicq)
# Internal read-only views (src/core/views.hpp) for the borrowed NumPy path.
target_include_directories(_core PRIVATE "${PROJECT_SOURCE_DIR}/src")
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${magicq_package_dir}")
foreach(config IN ITEMS Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER "${config}" config_upper)
  set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY_${config_upper} "${magicq_package_dir}"
    RUNTIME_OUTPUT_DIRECTORY_${config_upper} "${magicq_package_dir}")
endforeach()
magicq_relocatable(_core)

install(TARGETS _core LIBRARY DESTINATION magicq RUNTIME DESTINATION magicq)

# Type stubs are generated from the built module on every build. A cross-compiled module
# cannot be imported on the build machine, so such builds ship without _core.pyi.
if(NOT CMAKE_CROSSCOMPILING)
  nanobind_add_stub(magicq_core_stub
    INCLUDE_PRIVATE
    MODULE magicq._core
    OUTPUT "${magicq_package_dir}/_core.pyi"
    PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
    PATTERN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/stubgen_patterns.txt"
    DEPENDS _core "${CMAKE_CURRENT_SOURCE_DIR}/stubgen_patterns.txt")
  install(FILES "${magicq_package_dir}/_core.pyi" DESTINATION magicq)
endif()
