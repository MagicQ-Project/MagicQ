# A downstream project that pulls MagicQ in with FetchContent and has tests of its own.
#
#   git archive --format=tar.gz --prefix=MagicQ/ -o magicq.tar.gz HEAD
#   cmake -S tests/fetchcontent -B build-fetch -DMAGICQ_SOURCE_ARCHIVE="$PWD/magicq.tar.gz"
#   cmake --build build-fetch && ctest --test-dir build-fetch
#
# Without MAGICQ_SOURCE_ARCHIVE the enclosing checkout is used. Add -DSKBUILD=1 to act as a
# Python package built by scikit-build-core. Configuration fails if MagicQ adds any
# executable, module or test to this project: as a dependency it must contribute the library
# target MagicQ::magicq and nothing else.
cmake_minimum_required(VERSION 3.15)
project(MagicQFetchContentConsumer LANGUAGES CXX)
include(CTest)

set(MAGICQ_SOURCE_ARCHIVE "" CACHE FILEPATH "MagicQ source archive (e.g. git archive output)")
set(MAGICQ_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH "MagicQ source tree")
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
# Never satisfy the dependency with a MagicQ installed elsewhere on this machine.
set(FETCHCONTENT_TRY_FIND_PACKAGE_MODE NEVER)
include(FetchContent)
if(MAGICQ_SOURCE_ARCHIVE)
  FetchContent_Declare(magicq URL "${MAGICQ_SOURCE_ARCHIVE}")
else()
  FetchContent_Declare(magicq SOURCE_DIR "${MAGICQ_SOURCE_DIR}")
endif()
FetchContent_MakeAvailable(magicq)

function(magicq_collect dir)
  get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  get_property(tests DIRECTORY "${dir}" PROPERTY TESTS)
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(type STREQUAL "EXECUTABLE" OR type STREQUAL "MODULE_LIBRARY")
      list(APPEND magicq_leaks "${type} ${target}")
    endif()
  endforeach()
  foreach(test IN LISTS tests)
    list(APPEND magicq_leaks "test ${test}")
  endforeach()
  get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(subdir IN LISTS subdirs)
    magicq_collect("${subdir}")
  endforeach()
  set(magicq_leaks "${magicq_leaks}" PARENT_SCOPE)
endfunction()
set(magicq_leaks "")
magicq_collect("${magicq_SOURCE_DIR}")
if(magicq_leaks)
  list(JOIN magicq_leaks "\n  " leaks)
  message(FATAL_ERROR "MagicQ leaked into the consuming project:\n  ${leaks}")
endif()
if(NOT TARGET MagicQ::magicq)
  message(FATAL_ERROR "FetchContent did not provide MagicQ::magicq")
endif()

add_executable(fetch_consumer "${CMAKE_CURRENT_LIST_DIR}/../consumer/main.cpp")
target_link_libraries(fetch_consumer PRIVATE MagicQ::magicq)
add_test(NAME fetch_consumer COMMAND fetch_consumer)
