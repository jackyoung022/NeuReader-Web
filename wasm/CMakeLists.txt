cmake_minimum_required(VERSION 3.20)
project(neureader_wasm LANGUAGES C CXX)
if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "Use emcmake with the Emscripten SDK.")
endif()
if(NOT EXISTS "${NEUTTS_SOURCE}/runtime/include/neutts.h")
  message(FATAL_ERROR "NEUTTS_SOURCE must point to an official NeuTTS source checkout.")
endif()
if(NOT EXISTS "${NEUTTS_DATA}" OR NOT EXISTS "${NEUTTS_VOICES}/voices.json")
  message(FATAL_ERROR "Set NEUTTS_DATA and NEUTTS_VOICES to authorized upstream runtime resources.")
endif()
file(STRINGS "${NEUTTS_SOURCE}/runtime/VERSION" _runtime_version LIMIT_COUNT 1)
if(NOT _runtime_version STREQUAL "2.0.1")
  message(FATAL_ERROR "The first Chrome target is pinned to NeuTTS runtime v2.0.1.")
endif()
set(NEUTTS_SHARED OFF CACHE BOOL "" FORCE)
set(NEUTTS_CHINESE ON CACHE BOOL "" FORCE)
set(NEUTTS_JAPANESE OFF CACHE BOOL "" FORCE)
set(NEUTTS_CLI OFF CACHE BOOL "" FORCE)
set(NEUTTS_TESTS OFF CACHE BOOL "" FORCE)
set(NEUTTS_TELEMETRY_DEFAULT -1 CACHE STRING "" FORCE)
set(NEUTTS_TELEMETRY_URL "" CACHE STRING "" FORCE)
set(NEUTTS_ICU OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
set(GGML_CPU_REPACK OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
# CPU WASM SIMD experiment. Upstream native dependencies may need wasm patches.
option(NEUREADER_PTHREADS "Compile a separate experimental shared-memory runtime" OFF)
add_compile_options(-msimd128 $<$<COMPILE_LANGUAGE:CXX>:-fexceptions>)
if(NEUREADER_PTHREADS)
  add_compile_options(-pthread)
endif()
include(icu.cmake)
add_subdirectory("${NEUTTS_SOURCE}/runtime" upstream)
if(NOT TARGET neutts)
  message(FATAL_ERROR "Upstream did not expose target neutts; inspect the pinned runtime build configuration.")
endif()
# MEMFS doesn't have native zero-copy file mmap. Reuse the official file-read
# path instead of mapping weight files into another full buffer. Only replace
# this target's source in the build directory; upstream checkout stays intact.
set(_gguf_rel "src/runtime/src/gguf_file.cpp")
set(_gguf_src "${NEUTTS_SOURCE}/runtime/${_gguf_rel}")
file(READ "${_gguf_src}" _gguf_text)
set(_mmap_from "#if !defined(_WIN32)\n#define NEURUN_MMAP 1")
set(_mmap_to "#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)\n#define NEURUN_MMAP 1")
string(FIND "${_gguf_text}" "${_mmap_from}" _mmap_pos)
if(_mmap_pos EQUAL -1)
  message(FATAL_ERROR "Unexpected GGUF mapping source; review upstream v2.0.1 before changing it.")
endif()
string(REPLACE "${_mmap_from}" "${_mmap_to}" _gguf_text "${_gguf_text}")
set(_gguf_generated "${CMAKE_CURRENT_BINARY_DIR}/gguf_file_wasm.cpp")
file(WRITE "${_gguf_generated}" "${_gguf_text}")
get_target_property(_engine_sources neutts_engine SOURCES)
list(FIND _engine_sources "${_gguf_rel}" _gguf_index)
if(_gguf_index EQUAL -1)
  message(FATAL_ERROR "Pinned engine target sources changed; review GGUF source mapping.")
endif()
list(REMOVE_AT _engine_sources ${_gguf_index})
list(APPEND _engine_sources "${_gguf_generated}")
set_property(TARGET neutts_engine PROPERTY SOURCES "${_engine_sources}")
add_executable(neutts_web bridge.cpp)
target_compile_features(neutts_web PRIVATE cxx_std_17)
target_include_directories(neutts_web PRIVATE "${NEUTTS_SOURCE}/runtime/include")
target_link_libraries(neutts_web PRIVATE neutts)
target_link_options(neutts_web PRIVATE
  -msimd128 -fexceptions -sDISABLE_EXCEPTION_CATCHING=0 -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=worker
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=1073741824
  -sFORCE_FILESYSTEM=1 "-sEXPORTED_RUNTIME_METHODS=['ccall','FS']"
  --no-entry
  "SHELL:--preload-file \"${NEUTTS_DATA}@/neutts-data\""
  "SHELL:--preload-file \"${NEUTTS_VOICES}@/voices\"")
if(NEUREADER_PTHREADS)
  # Pre-create enough workers for separate generator/decoder GGML pools.
  # Strict pool failure is preferable to deadlocking inside a synchronous call.
  target_link_options(neutts_web PRIVATE -pthread -sPTHREAD_POOL_SIZE=12 -sPTHREAD_POOL_SIZE_STRICT=2)
endif()
set_target_properties(neutts_web PROPERTIES OUTPUT_NAME neutts SUFFIX ".mjs")

# An isolated frontend-only experimental executable, using the already
# compiled pinned upstream libraries; do not overwrite the production runtime.
if(NOT NEUREADER_PTHREADS)
  add_executable(neutts_frontend frontend.cpp "${NEUTTS_SOURCE}/runtime/src/written_text.cpp")
  target_compile_features(neutts_frontend PRIVATE cxx_std_17)
  target_include_directories(neutts_frontend PRIVATE "${NEUTTS_SOURCE}/runtime/src")
  target_link_libraries(neutts_frontend PRIVATE neutts_engine neutts_normaliser)
  target_link_options(neutts_frontend PRIVATE
    -msimd128 -fexceptions -sDISABLE_EXCEPTION_CATCHING=0 -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node
    -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=536870912
    -sFORCE_FILESYSTEM=1 "-sEXPORTED_RUNTIME_METHODS=['ccall','FS']"
    --no-entry
    "SHELL:--preload-file \"${NEUTTS_DATA}@/neutts-data\""
    "SHELL:--preload-file \"${NEUTTS_VOICES}@/voices\"")
  set_target_properties(neutts_frontend PROPERTIES OUTPUT_NAME frontend SUFFIX ".mjs")
endif()
