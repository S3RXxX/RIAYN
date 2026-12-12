cmake_minimum_required(VERSION 3.18)
project(riayn_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)

add_library(riayn_core SHARED src/riayn_core.cpp)
target_link_libraries(riayn_core PRIVATE OpenMP::OpenMP_CXX)

if(MSVC)
  # /arch:AVX2 enables AVX2 + FMA + F16C code generation
  target_compile_options(riayn_core PRIVATE /O2 /Oi /arch:AVX2 /W3)
else()
  target_compile_options(riayn_core PRIVATE -O3 -march=native -Wall)
endif()

# Put the library in cpp/build/lib regardless of generator / configuration,
# so Python finds it at one fixed place.
set_target_properties(riayn_core PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/lib
  LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/lib)
