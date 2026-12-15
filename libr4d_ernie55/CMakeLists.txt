# libr4d_ernie55: minimal RDNA4 (gfx12xx) kernel library for ERNIE-5.5.
# Compiles only the 33 .hip units needed by ERNIE-5.5 (HCA, DSA, MLA, mHC, IQ8R GEMM,
# gated_had_quant_i8g, IQR & MXFP4 MoE, DSpark block-7 walk, logits, and 2/3/4-rank all-reduce),
# cutting device code size by ~72% compared to full libr4d while sharing all .hip/.h/.cpp sources
# from ../libr4d so kernel fixes stay in one place.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr4d_ernie55 LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
if(NOT R4D_GPU_TARGETS)
  message(STATUS
    "libr4d_ernie55: RDNA4 (gfx12xx) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(R4D_ERNIE55_UNITS
  "r4d_hca|"
  "r4d_hca_mf|"
  "r4d_ernie_dsa|"
  "r4d_mla|"
  "r4d_moe|"
  "r4d_moe_iqr|"
  "r4d_moe_mxfp4|"
  "r4d_keyed|"
  "r4d_gemm_bf16_nt_m16|"
  "r4d_gemm_bf16_nt_m64|"
  "r4d_gemm_bf16_nt_tiled|"
  "r4d_gemm_i8a8|"
  "r4d_gemm_fp8a8|"
  "r4d_logits_gemm_i8|"
  "r4d_quant_act_fp8|"
  "r4d_fused_quant|"
  "r4d_rmsnorm_quant_i8|"
  "r4d_gram_accum|"
  "r4d_model_bf16|"
  "r4d_prefetch|"
  "r4d_idx_util|"
  "r4d_hc_bf16|"
  "r4d_ds41_walk|"
  "r4d_ar_entry|"
  "r4d_ar_gather_2rank|"
  "r4d_ar_gather_Nrank|"
  "r4d_ar_oneshot_2rank_exact|"
  "r4d_ar_oneshot_2rank_wht6|"
  "r4d_ar_oneshot_Nrank_exact|"
  "r4d_ar_twoshot_Nrank_exact|"
  "r4d_ar_twoshot_Nrank_ti8|"
  "r4d_ar_ln_had_quant_i8|"
  "r4d_ar_mhc_pcn|"
)

set(R4D_ERNIE55_UNIT_NAMES "")
set(R4D_ERNIE55_SRC "")
foreach(u ${R4D_ERNIE55_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/../libr4d/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libr4d_ernie55 unit ${unit}.hip is missing from ../libr4d")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND R4D_ERNIE55_UNIT_NAMES "${unit}")
  list(APPEND R4D_ERNIE55_SRC "${src}")
endforeach()

set(R4D_ERNIE55_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../libr4d")
set(R4D_ERNIE55_DECLARATION
  ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ernie55_rows.cpp
  ${R4D_ERNIE55_DIR}/r4d_layout.cpp
  ${R4D_ERNIE55_DIR}/r4d_fp8_layout.cpp
  ${R4D_ERNIE55_DIR}/r4d_iqr_layout.cpp
  ${R4D_ERNIE55_DIR}/r4d_shapes.cpp
  ${R4D_ERNIE55_DIR}/r4d_fuse.cpp
  ${R4D_ERNIE55_DIR}/r4d_hsimd.cpp)
rad_simd_level_objects(r4d_ernie55_hsimd ${R4D_ERNIE55_DIR}/r4d_hsimd_kernels.cpp R4D_ERNIE55_HSIMD_OBJS
                       DEFINE R4D_HSIMD_LEVEL INCLUDES ${R4D_ERNIE55_DIR})
list(APPEND R4D_ERNIE55_DECLARATION ${R4D_ERNIE55_HSIMD_OBJS})

rad_add_plugin(libr4d_ernie55 kernels
  SOURCES     ${R4D_ERNIE55_DECLARATION}
  HIP_SOURCES ${R4D_ERNIE55_SRC}
  GPU_TARGETS ${R4D_GPU_TARGETS}
  INCLUDES    ${R4D_ERNIE55_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)
rad_hipify(libr4d_ernie55 ${R4D_GPU_TARGETS})
set_target_properties(libr4d_ernie55 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# One-unit override target: -DR4D_OVERRIDE_UNITS=<unit>[;<unit>] builds only those .hip units
# into override_home/kernels/libr4d_ernie55.so against libr4d_ernie55 (or -DR4D_OVERRIDE_BASE=<.so>).
set(R4D_OVERRIDE_UNITS "" CACHE STRING
    "Semicolon-separated .hip unit stems to build as an override library")
set(R4D_OVERRIDE_BASE "" CACHE FILEPATH
    "Base kernel library .so for R4D_OVERRIDE_UNITS (default: the matching in-tree target)")

if(R4D_OVERRIDE_UNITS)
  set(_r4d_e55_want ON)
  if(R4D_OVERRIDE_BASE)
    get_filename_component(_r4d_ov_stem "${R4D_OVERRIDE_BASE}" NAME_WE)
    if(NOT _r4d_ov_stem STREQUAL "libr4d_ernie55")
      set(_r4d_e55_want OFF)
    endif()
  endif()
  set(_r4d_e55_ov_srcs "")
  foreach(_u ${R4D_OVERRIDE_UNITS})
    if(NOT "${_u}" IN_LIST R4D_ERNIE55_UNIT_NAMES)
      if(R4D_OVERRIDE_BASE AND _r4d_e55_want)
        message(FATAL_ERROR
          "R4D_OVERRIDE_UNITS: '${_u}' is not in libr4d_ernie55 (R4D_ERNIE55_UNITS)")
      endif()
      set(_r4d_e55_want OFF)
      break()
    endif()
    list(APPEND _r4d_e55_ov_srcs "${R4D_ERNIE55_DIR}/${_u}.hip")
  endforeach()
  if(_r4d_e55_want)
    set(_r4d_e55_base libr4d_ernie55)
    if(R4D_OVERRIDE_BASE)
      set(_r4d_e55_base "${R4D_OVERRIDE_BASE}")
    endif()
    rad_add_kernel_override(libr4d_ernie55_override
      BASE        "${_r4d_e55_base}"
      CUID_NAME   libr4d_ernie55
      HIP_SOURCES ${_r4d_e55_ov_srcs}
      GPU_TARGETS ${R4D_GPU_TARGETS}
      INCLUDES    ${R4D_ERNIE55_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)
    set_target_properties(libr4d_ernie55_override PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  endif()
endif()
