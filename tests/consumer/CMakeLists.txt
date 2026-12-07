cmake_minimum_required(VERSION 3.15)
project(MagicQConsumer LANGUAGES CXX)
find_package(MagicQ CONFIG REQUIRED)
add_executable(first_magic main.cpp)
target_link_libraries(first_magic PRIVATE MagicQ::magicq)

# The installed header and the installed CMake package version file must agree.
add_executable(magicq_version_check version_check.cpp)
target_link_libraries(magicq_version_check PRIVATE MagicQ::magicq)
target_compile_definitions(magicq_version_check PRIVATE MAGICQ_PACKAGE_VERSION="${MagicQ_VERSION}")

enable_testing()
add_test(NAME first_magic COMMAND first_magic)
add_test(NAME version_check COMMAND magicq_version_check)
