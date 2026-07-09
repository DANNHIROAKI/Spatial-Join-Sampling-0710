cmake_minimum_required(VERSION 3.20)
project(anchor_experiments LANGUAGES CXX)

find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

option(ANCHOR_EXPERIMENTS_ENABLE_MARCH_NATIVE "Build with -march=native" OFF)
set(ANCHOR_EXPERIMENTS_OPT_FLAG "" CACHE STRING "Optional extra optimization flag appended uniformly to all runner targets.")
set(ANCHOR_EXPERIMENTS_DIMS "1;2;3;4;5" CACHE STRING "Semicolon-separated ANCHOR dimensions to build; valid entries are 1;2;3;4;5; main experiments use 2;3;4;5.")
set(ANCHOR_EXPERIMENTS_TEST_MAX_DIM "3" CACHE STRING "Maximum dimension instantiated by the ANCHOR C++ smoke test; set to 5 for full high-dimensional smoke coverage.")

execute_process(
  COMMAND git rev-parse --short=12 HEAD
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  OUTPUT_VARIABLE SJSX_GIT_COMMIT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
if(NOT SJSX_GIT_COMMIT)
  set(SJSX_GIT_COMMIT "unknown")
endif()

add_library(exp_common INTERFACE)
target_include_directories(exp_common INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp/algorithms/anchor/include
)
target_link_libraries(exp_common INTERFACE Threads::Threads)
target_compile_definitions(exp_common INTERFACE
  SJSX_BUILD_TYPE="$<CONFIG>"
  SJSX_GIT_COMMIT="${SJSX_GIT_COMMIT}"
  SJSX_BUILD_PROFILE="ANCHOR-Experiments"
)

option(ANCHOR_EXPERIMENTS_WARNINGS "Enable extra compiler warnings" OFF)
if(ANCHOR_EXPERIMENTS_WARNINGS)
  target_compile_options(exp_common INTERFACE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
  )
endif()
if(ANCHOR_EXPERIMENTS_ENABLE_MARCH_NATIVE)
  target_compile_options(exp_common INTERFACE $<$<CXX_COMPILER_ID:GNU,Clang>:-march=native>)
endif()

function(apply_runner_options target_name)
  if(ANCHOR_EXPERIMENTS_OPT_FLAG)
    target_compile_options(${target_name} PRIVATE $<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang>>:${ANCHOR_EXPERIMENTS_OPT_FLAG}>)
  endif()
endfunction()

add_library(sweeprt STATIC cpp/algorithms/sweeprt/src/sweeprt.cpp)
target_include_directories(sweeprt PUBLIC cpp/algorithms/sweeprt/include)
target_link_libraries(sweeprt PUBLIC exp_common)
apply_runner_options(sweeprt)

add_library(liftedrt STATIC cpp/algorithms/liftedrt/src/liftedrt.cpp)
target_include_directories(liftedrt PUBLIC cpp/algorithms/liftedrt/include)
target_link_libraries(liftedrt PUBLIC exp_common)
apply_runner_options(liftedrt)

function(add_anchor_runner dim)
  add_executable(anchor_runner_d${dim} cpp/runners/anchor_runner.cpp)
  target_include_directories(anchor_runner_d${dim} PRIVATE cpp/algorithms/anchor/include)
  target_compile_definitions(anchor_runner_d${dim} PRIVATE ANCHOR_SINGLE_DIM=${dim})
  target_link_libraries(anchor_runner_d${dim} PRIVATE exp_common)
  apply_runner_options(anchor_runner_d${dim})
  set_target_properties(anchor_runner_d${dim} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endfunction()

foreach(dim IN LISTS ANCHOR_EXPERIMENTS_DIMS)
  if(NOT dim MATCHES "^[1-5]$")
    message(FATAL_ERROR "ANCHOR_EXPERIMENTS_DIMS entries must be in {1,2,3,4,5}; got ${dim}")
  endif()
  add_anchor_runner(${dim})
endforeach()


add_executable(sweeprt_runner cpp/runners/sweeprt_runner.cpp)
target_link_libraries(sweeprt_runner PRIVATE exp_common sweeprt)
apply_runner_options(sweeprt_runner)
set_target_properties(sweeprt_runner PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(liftedrt_runner cpp/runners/liftedrt_runner.cpp)
target_link_libraries(liftedrt_runner PRIVATE exp_common liftedrt)
apply_runner_options(liftedrt_runner)
set_target_properties(liftedrt_runner PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_executable(brute_force_join cpp/validators/brute_force_join.cpp)
target_link_libraries(brute_force_join PRIVATE exp_common)
apply_runner_options(brute_force_join)
set_target_properties(brute_force_join PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

enable_testing()
add_executable(test_sweeprt tests/cpp/test_sweeprt.cpp)
target_link_libraries(test_sweeprt PRIVATE sweeprt exp_common)
apply_runner_options(test_sweeprt)
set_target_properties(test_sweeprt PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sweeprt_core COMMAND test_sweeprt)

add_executable(test_liftedrt tests/cpp/test_liftedrt.cpp)
target_link_libraries(test_liftedrt PRIVATE liftedrt exp_common)
apply_runner_options(test_liftedrt)
set_target_properties(test_liftedrt PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME liftedrt_core COMMAND test_liftedrt)

add_executable(test_anchor_ac_as_smoke tests/cpp/test_anchor_ac_as_smoke.cpp)
target_include_directories(test_anchor_ac_as_smoke PRIVATE cpp/algorithms/anchor/include)
target_compile_definitions(test_anchor_ac_as_smoke PRIVATE ANCHOR_SMOKE_MAX_DIM=${ANCHOR_EXPERIMENTS_TEST_MAX_DIM})
target_link_libraries(test_anchor_ac_as_smoke PRIVATE exp_common)
apply_runner_options(test_anchor_ac_as_smoke)
set_target_properties(test_anchor_ac_as_smoke PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME anchor_ac_as_smoke COMMAND test_anchor_ac_as_smoke)

