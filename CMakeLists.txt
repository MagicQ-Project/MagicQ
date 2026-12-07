cmake_minimum_required(VERSION 3.15)
project(MagicQ VERSION 0.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
find_package(Threads REQUIRED)

option(MAGICQ_EXAMPLES "Build the introductory examples and tutorials" ON)
option(MAGICQ_BENCHMARKS "Build the CPU benchmarks" ON)
set(applications_default ON)
if(DEFINED MAGICQ_RESEARCH)
  set(applications_default "${MAGICQ_RESEARCH}")
endif()
option(MAGICQ_APPLICATIONS "Build the many-body applications" ${applications_default})
unset(applications_default)

# Keep documented commands valid for every executable built in a subdirectory.
if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()
add_library(magicq SHARED)
add_library(MagicQ::magicq ALIAS magicq)
target_compile_features(magicq PUBLIC cxx_std_17)
target_link_libraries(magicq PRIVATE Threads::Threads)
target_include_directories(magicq SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen")
# Preserve the former installed model header for source compatibility.
set(compat_dir "${CMAKE_CURRENT_BINARY_DIR}/compat")
file(MAKE_DIRECTORY "${compat_dir}/magicq")
configure_file(cmake/model_compat.hpp "${compat_dir}/magicq/research.hpp" COPYONLY)
target_include_directories(magicq PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${compat_dir}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(magicq PROPERTIES VERSION ${PROJECT_VERSION}
  SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}" WINDOWS_EXPORT_ALL_SYMBOLS ON)
add_subdirectory(src)
if(MAGICQ_EXAMPLES)
  add_subdirectory(examples)
endif()
if(MAGICQ_APPLICATIONS)
  add_subdirectory(applications)
endif()
if(MAGICQ_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

install(TARGETS magicq EXPORT MagicQTargets RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES "${compat_dir}/magicq/research.hpp" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/magicq)
install(EXPORT MagicQTargets NAMESPACE MagicQ:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/MagicQ)
configure_package_config_file(cmake/MagicQConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/MagicQConfig.cmake" INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/MagicQ)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/MagicQConfigVersion.cmake" VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/MagicQConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/MagicQConfigVersion.cmake" DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/MagicQ)

install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/MagicQ)
install(FILES
  third_party/eigen/LICENSE
  third_party/eigen/COPYING.README
  third_party/eigen/COPYING.MPL2
  third_party/eigen/COPYING.APACHE
  third_party/eigen/COPYING.BSD
  third_party/eigen/COPYING.MINPACK
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/MagicQ/eigen)
