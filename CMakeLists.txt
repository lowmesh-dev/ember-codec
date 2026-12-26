# Ember voice codec. Copyright (c) 2026 LowMesh LLC.
# SPDX-License-Identifier: CC-BY-NC-4.0
#
# Builds the command line tool `ember` and, if wanted, a shared library with the C interface of src/ember.h.
# `ctest` then checks that the build gives exactly the bytes and samples of the reference build.
#
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
#
# GCC or Clang is needed (on Windows: MinGW-w64 or Clang); the engine uses their built-ins.
cmake_minimum_required(VERSION 3.16)
project(ember LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR "Ember needs GCC or Clang (on Windows: MinGW-w64, or clang). The Microsoft compiler does not build it.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)          # gnu++17: the engine uses M_PI and the compilers' built-ins

option(EMBER_SHARED "Also build the shared library (libember) with the C interface" OFF)
option(EMBER_FMA "x86 only: use the processor's fused multiply-add. Switch it off for processors older than about 2013: the output is the same, the speed about half" ON)

# Every machine must come to the same numbers, bit for bit: the compiler may not fuse or reorder float operations.
# Do not add -ffast-math or -Ofast.
set(EMBER_FLAGS -O2 -ffp-contract=off -fno-math-errno)
if(EMBER_FMA AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i[3-6]86")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-mfma EMBER_HAS_MFMA)
  if(EMBER_HAS_MFMA)
    list(APPEND EMBER_FLAGS -mfma)
  endif()
endif()

set(EMBER_SOURCES src/e2_engine.cpp src/ember_api.cpp)
find_package(Threads REQUIRED)

add_library(ember_static STATIC ${EMBER_SOURCES})
target_include_directories(ember_static PUBLIC src)
target_compile_options(ember_static PRIVATE ${EMBER_FLAGS})
target_link_libraries(ember_static PUBLIC Threads::Threads)
set_target_properties(ember_static PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(ember src/ember_cli.cpp)
target_link_libraries(ember PRIVATE ember_static)
if(MINGW)
  target_link_options(ember PRIVATE -static)       # one file that runs without the compiler's own libraries beside it
endif()

if(EMBER_SHARED)
  add_library(ember_shared SHARED ${EMBER_SOURCES})
  target_include_directories(ember_shared PUBLIC src)
  target_compile_definitions(ember_shared PUBLIC EMBER_SHARED)
  target_compile_options(ember_shared PRIVATE ${EMBER_FLAGS} -fvisibility=hidden)
  target_link_libraries(ember_shared PUBLIC Threads::Threads)
  set_target_properties(ember_shared PROPERTIES OUTPUT_NAME ember)
  if(MINGW)
    target_link_options(ember_shared PRIVATE -static)
  endif()
endif()

enable_testing()
add_test(NAME same_bytes COMMAND ${CMAKE_COMMAND} -DEMBER=$<TARGET_FILE:ember> -DDIR=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR} -P ${CMAKE_SOURCE_DIR}/tests/same_bytes.cmake)
