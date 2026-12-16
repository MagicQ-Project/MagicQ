cmake_minimum_required(VERSION 3.15)

# The version is defined once, in include/magicq/version.hpp.
# A header bump must regenerate the installed package version on incremental builds.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/include/magicq/version.hpp")
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/include/magicq/version.hpp" magicq_version_lines
     REGEX "^#define MAGICQ_VERSION_(MAJOR|MINOR|PATCH) [0-9]+$")
foreach(part MAJOR MINOR PATCH)
  if(NOT magicq_version_lines MATCHES "MAGICQ_VERSION_${part} ([0-9]+)")
    message(FATAL_ERROR "include/magicq/version.hpp does not define MAGICQ_VERSION_${part}")
  endif()
  set(magicq_version_${part} "${CMAKE_MATCH_1}")
endforeach()
project(MagicQ
  VERSION ${magicq_version_MAJOR}.${magicq_version_MINOR}.${magicq_version_PATCH}
  LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

# Defaults depend on how MagicQ is built:
#  * standalone (top-level native build): everything, as before;
#  * as a dependency (add_subdirectory or FetchContent): only the library;
#  * as MagicQ's own wheel (top-level, scikit-build-core sets SKBUILD): a static library
#    linked into magicq._core, with no C++ tests, programs or install rules;
#  * as a dependency of another scikit-build project (SKBUILD is inherited from the
#    parent): only a static library, which installs nothing into the parent's wheel.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(MAGICQ_TOP_LEVEL ON)
else()
  set(MAGICQ_TOP_LEVEL OFF)
endif()
set(magicq_standalone OFF)
set(magicq_wheel OFF)
if(MAGICQ_TOP_LEVEL AND SKBUILD)
  set(magicq_wheel ON)
elseif(MAGICQ_TOP_LEVEL)
  set(magicq_standalone ON)
  include(CTest)
endif()
if(SKBUILD)
  set(magicq_native OFF)
else()
  set(magicq_native ON)
endif()

option(MAGICQ_EXAMPLES "Build the introductory examples and tutorials" ${magicq_standalone})
option(MAGICQ_BENCHMARKS "Build the CPU benchmarks" ${magicq_standalone})
set(applications_default ${magicq_standalone})
if(DEFINED MAGICQ_RESEARCH)
  set(applications_default "${MAGICQ_RESEARCH}")
endif()
option(MAGICQ_APPLICATIONS "Build the many-body applications" ${applications_default})
unset(applications_default)
option(MAGICQ_TESTS "Build the C++ tests (a top-level build also honours BUILD_TESTING)"
       ${magicq_standalone})
option(MAGICQ_PYTHON "Build the Python extension module magicq._core" ${magicq_wheel})
option(MAGICQ_SHARED "Build libmagicq as a shared library" ${magicq_native})
option(MAGICQ_INSTALL "Install the C++ library, headers and CMake package" ${magicq_native})

# Keep documented commands valid for every executable built in a subdirectory.
if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# A wheel, MagicQ's own or a parent's, must not carry paths of the machine that built it.
function(magicq_relocatable target)
  if(SKBUILD)
    target_compile_options(${target} PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffile-prefix-map=${PROJECT_SOURCE_DIR}/=>
      $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffile-prefix-map=${PROJECT_BINARY_DIR}/=>)
  endif()
endfunction()

if(MAGICQ_SHARED)
  add_library(magicq SHARED)
else()
  add_library(magicq STATIC)
  set_target_properties(magicq PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
add_library(MagicQ::magicq ALIAS magicq)
target_compile_features(magicq PUBLIC cxx_std_17)
target_link_libraries(magicq PRIVATE Threads::Threads)
target_include_directories(magicq SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen")
# Eigen keeps temporaries of up to EIGEN_STACK_ALLOCATION_LIMIT bytes on the stack, 128 KiB by
# default. On musl a new thread gets a 128 KiB stack, and CPython 3.13 and older keep that size
# for Python threads there, so matrix products overflowed it. Larger temporaries go to the heap.
target_compile_definitions(magicq PRIVATE EIGEN_STACK_ALLOCATION_LIMIT=16384)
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
magicq_relocatable(magicq)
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
if(MAGICQ_TESTS AND (BUILD_TESTING OR NOT MAGICQ_TOP_LEVEL))
  enable_testing()
  add_subdirectory(tests)
endif()
if(MAGICQ_PYTHON)
  add_subdirectory(python)
endif()

if(MAGICQ_INSTALL)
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
    third_party/licenses/eigen-file-notices.txt
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/MagicQ/eigen)
endif()
