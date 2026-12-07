cmake_minimum_required(VERSION 3.20)
project(qpu_vm VERSION 2.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(qpu_core INTERFACE)
target_include_directories(qpu_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(qpu_core INTERFACE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -Wall -Wextra -Wpedantic -Wunused>
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
)

add_executable(qpu_vm src/main.cpp)
target_link_libraries(qpu_vm PRIVATE qpu_core)

add_executable(live_property_suite tests/live_property_suite.cpp)
target_link_libraries(live_property_suite PRIVATE qpu_core)

add_executable(bench_qft benchmarks/bench_qft.cpp)
target_link_libraries(bench_qft PRIVATE qpu_core)

enable_testing()
add_test(NAME live_property_suite COMMAND live_property_suite)
