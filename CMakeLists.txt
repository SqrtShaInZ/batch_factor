cmake_minimum_required(VERSION 3.16)
project(batch_factor LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(BUILD_TESTS "Build tests" OFF)

# Configurable dependency locations
set(GWNUM_INCLUDE_DIR "" CACHE PATH "Path to GWNUM/giants headers (gwnum.h, giants.h)")
set(GWNUM_LIBRARY "" CACHE FILEPATH "Path to GWNUM library (libgwnum.a / gwnum.lib)")
set(GMP_ECM_INCLUDE_DIR "" CACHE PATH "Path to GMP-ECM headers (ecm.h)")
set(GMP_ECM_LIBRARY "" CACHE FILEPATH "Path to GMP-ECM library (libecm)")
set(LIBDIVIDE_INCLUDE_DIR "" CACHE PATH "Path to libdivide header directory")

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

find_path(GMP_INCLUDE_DIR NAMES gmp.h)
find_library(GMP_LIBRARY NAMES gmp)
find_library(GMPXX_LIBRARY NAMES gmpxx)

find_path(PARI_INCLUDE_DIR NAMES pari/pari.h)
find_library(PARI_LIBRARY NAMES pari)

find_path(ECM_INCLUDE_DIR NAMES ecm.h HINTS ${GMP_ECM_INCLUDE_DIR})
find_library(ECM_LIBRARY NAMES ecm HINTS ${GMP_ECM_LIBRARY})

find_path(GWNUM_INC NAMES gwnum.h HINTS ${GWNUM_INCLUDE_DIR})
find_library(GWNUM_LIB NAMES gwnum HINTS ${GWNUM_LIBRARY})

find_path(LIBDIVIDE_INC NAMES libdivide.h HINTS ${LIBDIVIDE_INCLUDE_DIR})

if(NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY)
  message(FATAL_ERROR "GMP not found. Set GMP_INCLUDE_DIR/GMP_LIBRARY.")
endif()
if(NOT GMPXX_LIBRARY)
  message(FATAL_ERROR "gmpxx not found. Set GMPXX_LIBRARY.")
endif()
if(NOT PARI_INCLUDE_DIR OR NOT PARI_LIBRARY)
  message(FATAL_ERROR "PARI/GP not found. Set PARI_INCLUDE_DIR/PARI_LIBRARY.")
endif()
if(NOT ECM_INCLUDE_DIR OR NOT ECM_LIBRARY)
  message(FATAL_ERROR "GMP-ECM not found. Set GMP_ECM_INCLUDE_DIR/GMP_ECM_LIBRARY.")
endif()
if(NOT GWNUM_INC OR NOT GWNUM_LIB)
  message(FATAL_ERROR "GWNUM not found. Set GWNUM_INCLUDE_DIR/GWNUM_LIBRARY.")
endif()
if(NOT LIBDIVIDE_INC)
  message(FATAL_ERROR "libdivide.h not found. Set LIBDIVIDE_INCLUDE_DIR.")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${GMP_INCLUDE_DIR})
include_directories(${PARI_INCLUDE_DIR})
include_directories(${ECM_INCLUDE_DIR})
include_directories(${GWNUM_INC})
include_directories(${LIBDIVIDE_INC})

add_library(gw_utility_c OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/gw_utility.new.c)
# Compile as C (CMake will based on extension, but be explicit)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/gw_utility.new.c PROPERTIES LANGUAGE C)

set(NUMTOOL_SOURCES
  src/numtool/batch.cpp
  src/numtool/batch_prove.cpp
  src/numtool/primorial.cpp
  src/numtool/sort_proof.cpp
  src/numtool/treegcd.cpp
  src/numtool/pipeline.cpp
  src/numtool/pari_utils.cpp
)

add_executable(numtool ${NUMTOOL_SOURCES} $<TARGET_OBJECTS:gw_utility_c>)
set_target_properties(numtool PROPERTIES POSITION_INDEPENDENT_CODE OFF)
target_link_options(numtool PRIVATE -no-pie)
target_link_libraries(numtool PRIVATE
  ${ECM_LIBRARY}
  ${PARI_LIBRARY}
  ${GWNUM_LIB}
  ${GMPXX_LIBRARY}
  ${GMP_LIBRARY}
  OpenMP::OpenMP_CXX
  Threads::Threads
  m
)
# gw_utility.c uses sqrt; needs m. Also may need -lstdc++ not needed since linker is C++.

add_executable(primepi src/primepi/li.cpp)
target_link_libraries(primepi PRIVATE OpenMP::OpenMP_CXX m)
# libdivide is header-only

if(BUILD_TESTS)
  enable_testing()
  add_executable(test_primepi tests/test_primepi.cpp)
  target_link_libraries(test_primepi PRIVATE OpenMP::OpenMP_CXX m)
  add_test(NAME primepi_basic COMMAND test_primepi)
endif()

install(TARGETS numtool primepi RUNTIME DESTINATION bin)
