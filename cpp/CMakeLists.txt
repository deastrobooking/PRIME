cmake_minimum_required(VERSION 3.20)

project(prime_layout_facts VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(PRIME_TRITON_SOURCE_DIR "" CACHE PATH
    "Triton source checkout (required for a Triton 3.7 source build)")
set(PRIME_TRITON_BUILD_DIR "" CACHE PATH
    "Configured Triton CMake build directory containing generated headers")
set(PRIME_TRITON_PACKAGE_DIR "" CACHE PATH
    "Installed Triton package containing include/ and _C/libtriton")
set(PRIME_LLVM_INSTALL_DIR "" CACHE PATH
    "LLVM/MLIR installation used to build Triton")
set(PRIME_TRITON_LIBRARY "" CACHE FILEPATH "Exact libtriton shared library")
set(PRIME_TRITON_OPT "" CACHE FILEPATH "Exact triton-opt executable")

set(_prime_triton_include_dirs)

if(TARGET triton)
  # Embedded development mode: this directory was added to an existing Triton
  # CMake build. Triton's parent scope already supplies LLVM/MLIR includes.
  set(_prime_triton_target triton)
  if(DEFINED CMAKE_SOURCE_DIR)
    list(APPEND _prime_triton_include_dirs
         "${CMAKE_SOURCE_DIR}" "${CMAKE_SOURCE_DIR}/include"
         "${CMAKE_BINARY_DIR}/include")
  endif()
else()
  if(PRIME_TRITON_PACKAGE_DIR)
    get_filename_component(PRIME_TRITON_PACKAGE_DIR
                           "${PRIME_TRITON_PACKAGE_DIR}" ABSOLUTE)
    list(APPEND _prime_triton_include_dirs
         "${PRIME_TRITON_PACKAGE_DIR}/include")
    if(NOT PRIME_TRITON_LIBRARY)
      find_library(_prime_discovered_triton_library NAMES triton
                   PATHS "${PRIME_TRITON_PACKAGE_DIR}/_C" NO_DEFAULT_PATH
                   REQUIRED)
      set(PRIME_TRITON_LIBRARY "${_prime_discovered_triton_library}"
          CACHE FILEPATH "Exact libtriton shared library" FORCE)
    endif()
  elseif(PRIME_TRITON_SOURCE_DIR AND PRIME_TRITON_BUILD_DIR)
    get_filename_component(PRIME_TRITON_SOURCE_DIR
                           "${PRIME_TRITON_SOURCE_DIR}" ABSOLUTE)
    get_filename_component(PRIME_TRITON_BUILD_DIR
                           "${PRIME_TRITON_BUILD_DIR}" ABSOLUTE)
    list(APPEND _prime_triton_include_dirs
         "${PRIME_TRITON_SOURCE_DIR}"
         "${PRIME_TRITON_SOURCE_DIR}/include"
         "${PRIME_TRITON_BUILD_DIR}"
         "${PRIME_TRITON_BUILD_DIR}/include")
    if(NOT PRIME_TRITON_LIBRARY)
      find_library(_prime_discovered_triton_library NAMES triton
                   PATHS
                   "${PRIME_TRITON_SOURCE_DIR}/python/triton/_C"
                   "${PRIME_TRITON_BUILD_DIR}/lib"
                   "${PRIME_TRITON_BUILD_DIR}/python/triton/_C"
                   NO_DEFAULT_PATH REQUIRED)
      set(PRIME_TRITON_LIBRARY "${_prime_discovered_triton_library}"
          CACHE FILEPATH "Exact libtriton shared library" FORCE)
    endif()
  else()
    message(FATAL_ERROR
      "Choose one dependency mode: set PRIME_TRITON_PACKAGE_DIR, or set both "
      "PRIME_TRITON_SOURCE_DIR and PRIME_TRITON_BUILD_DIR. See cpp/README.md.")
  endif()

  if(PRIME_LLVM_INSTALL_DIR AND NOT MLIR_DIR)
    set(MLIR_DIR "${PRIME_LLVM_INSTALL_DIR}/lib/cmake/mlir")
  endif()
  find_package(MLIR REQUIRED CONFIG)
  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
  list(APPEND _prime_triton_include_dirs ${MLIR_INCLUDE_DIRS}
       ${LLVM_INCLUDE_DIRS})
  add_definitions(${LLVM_DEFINITIONS})

  if(NOT EXISTS "${PRIME_TRITON_LIBRARY}")
    message(FATAL_ERROR
      "PRIME_TRITON_LIBRARY does not exist: ${PRIME_TRITON_LIBRARY}")
  endif()

  add_library(prime_imported_triton SHARED IMPORTED GLOBAL)
  set_target_properties(prime_imported_triton PROPERTIES
                        IMPORTED_LOCATION "${PRIME_TRITON_LIBRARY}")
  add_library(PRIME::triton ALIAS prime_imported_triton)
  set(_prime_triton_target PRIME::triton)
endif()

set(_prime_plugin_header "")
foreach(_include_dir IN LISTS _prime_triton_include_dirs)
  if(EXISTS "${_include_dir}/triton/Tools/PluginUtils.h")
    set(_prime_plugin_header "${_include_dir}/triton/Tools/PluginUtils.h")
    break()
  endif()
endforeach()
if(NOT _prime_plugin_header)
  message(FATAL_ERROR
    "Triton plugin headers were not found. The build/package must expose "
    "triton/Tools/PluginUtils.h and be compiled with TRITON_EXT_ENABLED=1.")
endif()
set(_prime_version_header "")
foreach(_include_dir IN LISTS _prime_triton_include_dirs)
  if(EXISTS "${_include_dir}/triton/Version.h")
    set(_prime_version_header "${_include_dir}/triton/Version.h")
    break()
  endif()
endforeach()
if(NOT _prime_version_header)
  message(FATAL_ERROR
    "Generated triton/Version.h was not found. Check PRIME_TRITON_BUILD_DIR; "
    "source-only headers are insufficient for an ABI-safe plugin build.")
endif()
file(STRINGS "${_prime_plugin_header}" _prime_plugin_api_line
     REGEX "^#define TRITON_PLUGIN_API_VERSION [0-9]+$")
if(NOT _prime_plugin_api_line MATCHES "TRITON_PLUGIN_API_VERSION 2$")
  message(FATAL_ERROR
    "PrimeLayoutFacts requires Triton plugin ABI 2; found: "
    "${_prime_plugin_api_line}")
endif()

add_library(PrimeLayoutFacts SHARED
  lib/LayoutFactsPass.cpp
  lib/Plugin.cpp)

target_include_directories(PrimeLayoutFacts
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${_prime_triton_include_dirs})
target_compile_definitions(PrimeLayoutFacts PRIVATE __STDC_FORMAT_MACROS)
target_compile_options(PrimeLayoutFacts PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden>
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>
  $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>)
target_link_libraries(PrimeLayoutFacts PRIVATE ${_prime_triton_target})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(PrimeLayoutFacts PRIVATE "-Wl,--no-as-needed")
elseif(APPLE)
  target_link_options(PrimeLayoutFacts PRIVATE "-undefined" "dynamic_lookup")
endif()

set_target_properties(PrimeLayoutFacts PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "PrimeLayoutFacts"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)

if(PRIME_TRITON_LIBRARY)
  get_filename_component(_prime_triton_library_dir
                         "${PRIME_TRITON_LIBRARY}" DIRECTORY)
  set_property(TARGET PrimeLayoutFacts PROPERTY BUILD_RPATH
               "${_prime_triton_library_dir}")
endif()

install(TARGETS PrimeLayoutFacts
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

if(BUILD_TESTING)
  if(NOT PRIME_TRITON_OPT AND PRIME_TRITON_BUILD_DIR AND
     EXISTS "${PRIME_TRITON_BUILD_DIR}/bin/triton-opt")
    set(PRIME_TRITON_OPT "${PRIME_TRITON_BUILD_DIR}/bin/triton-opt")
  endif()
  if(PRIME_TRITON_OPT)
    add_test(
      NAME prime_layout_facts_no_gpu
      COMMAND "${CMAKE_COMMAND}"
        "-DTRITON_OPT=${PRIME_TRITON_OPT}"
        "-DTRITON_LIBRARY=${PRIME_TRITON_LIBRARY}"
        "-DPLUGIN=$<TARGET_FILE:PrimeLayoutFacts>"
        "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tests/layout_facts.mlir"
        "-DREPORT=${CMAKE_CURRENT_BINARY_DIR}/layout_facts.report.json"
        "-DIR_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/layout_facts.output.mlir"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_layout_facts_test.cmake")
  else()
    message(STATUS
      "PRIME_TRITON_OPT is unset; the GPU-free plugin integration test is skipped")
  endif()
endif()
