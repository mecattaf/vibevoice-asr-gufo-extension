# Registration entry only; the provider lives in the HIP module target below.
gufo_extension_target(
  NAME gufo_vibevoice_asr
  SOURCES src/vibevoice/register.cpp
  LINK_LIBRARIES gufo_ext_runtime
)

# Native Microsoft VibeVoice-ASR (both causal audio encoders, the Qwen2.5
# decoder with AOTriton attention, the optional exact-target DFlash2 draft) and
# the dots.scribe-mini and dots.scribe 30B models (src/dots).
gufo_extension_target(
  NAME gufo_vibevoice_asr_hip
  SOURCES
    src/vibevoice/model_files.cpp
    src/vibevoice/dflash_model.cpp
    src/common/qwen_tokenizer.cpp
    src/vibevoice/tokenizer.cpp
    src/vibevoice/transcript.cpp
    src/vibevoice/runner.cpp
    src/vibevoice/provider.cpp
    src/dots/config.cpp
    src/dots/tokenizer.cpp
    src/dots/prompt.cpp
    src/dots/selector.cpp
    src/dots/transcript.cpp
    src/dots/runner.cpp
    src/dots/provider.cpp
    src/dots/hip/audio_encoder.cpp
    src/dots/hip/text_decoder.cpp
    src/vibevoice/hip/audio_encoder.cpp
    src/vibevoice/hip/text_decoder.cpp
    src/vibevoice/hip/dflash.cpp
    src/vibevoice/hip/blas.cpp
  LINK_LIBRARIES
    gufo_ext_runtime gufo_ext_core gufo_ext_hip ICU::uc
    hip::host roc::hipblas roc::hipblaslt PkgConfig::granite-aotriton
)
if(TARGET gufo_vibevoice_asr_hip)
  # Check the build requirements before any compile, by reading files and
  # targets only (README "Build requirements"). Gufo's pkg_check_modules call
  # for the declared module set granite-aotriton_VERSION, _INCLUDEDIR, _LIBDIR.
  foreach(_vibevoice_target IN ITEMS ICU::uc hip::host roc::hipblas
          roc::hipblaslt)
    if(NOT TARGET ${_vibevoice_target})
      message(FATAL_ERROR
        "vibevoice_asr: this Gufo SDK has no ${_vibevoice_target} target. The "
        "extension needs ICU (its own Qwen tokenizer) and the ROCm HIP, "
        "hipBLAS and hipBLASLt targets of a HIP build; see README "
        "\"Build requirements\".")
    endif()
  endforeach()
  if("${granite-aotriton_INCLUDEDIR}" STREQUAL "" OR
     "${granite-aotriton_LIBDIR}" STREQUAL "")
    message(FATAL_ERROR
      "vibevoice_asr: pkg-config module granite-aotriton defines no includedir "
      "or libdir; use the flake's aotriton output (nix build .#aotriton)")
  endif()
  if(NOT "${granite-aotriton_VERSION}" STREQUAL "0.14.50")
    message(FATAL_ERROR
      "vibevoice_asr: pkg-config module granite-aotriton has version "
      "'${granite-aotriton_VERSION}', not 0.14.50, the AOTriton the attention "
      "path was qualified with; use the flake's aotriton output.")
  endif()
  foreach(_vibevoice_check IN ITEMS
      "${granite-aotriton_INCLUDEDIR}/aotriton/flash.h|the AOTriton header"
      "${granite-aotriton_LIBDIR}/libaotriton_v2.so.0.14.50|the AOTriton library"
      "${granite-aotriton_LIBDIR}/aotriton.images/amd-gfx115x/flash/attn_fwd.zip|the gfx115x attention images")
    string(REPLACE "|" ";" _vibevoice_check "${_vibevoice_check}")
    list(GET _vibevoice_check 0 _vibevoice_path)
    list(GET _vibevoice_check 1 _vibevoice_what)
    if(NOT EXISTS "${_vibevoice_path}" OR IS_DIRECTORY "${_vibevoice_path}")
      message(FATAL_ERROR
        "vibevoice_asr: missing ${_vibevoice_path} (${_vibevoice_what}). The "
        "granite-aotriton pkg-config module must describe the flake's aotriton "
        "output or an installation with the same files.")
    endif()
  endforeach()
  target_compile_definitions(gufo_vibevoice_asr_hip PRIVATE ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_vibevoice_asr_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(gufo_vibevoice_asr_hip PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  gufo_extension_hip_sources(gufo_vibevoice_asr_hip
    SOURCES src/vibevoice/hip/audio_ops.hip src/vibevoice/hip/text_ops.hip
      src/vibevoice/hip/aot_attention.hip src/vibevoice/hip/dflash_ops.hip
      src/dots/hip/audio_ops.hip src/dots/hip/text_ops.hip)
endif()

# CPU contract tests (check_pr).
gufo_extension_target(
  NAME vibevoice_contract_test
  SOURCES tests/vibevoice/contract_test.cpp src/vibevoice/model_files.cpp
    src/vibevoice/transcript.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET vibevoice_contract_test)
  add_test(NAME vibevoice_asr.contract COMMAND vibevoice_contract_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/vibevoice/fixtures/config.json")
  set_tests_properties(vibevoice_asr.contract PROPERTIES
    LABELS "vibevoice-asr;cpu")
endif()

gufo_extension_target(
  NAME vibevoice_model_files_test
  SOURCES tests/vibevoice/model_files_test.cpp src/vibevoice/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET vibevoice_model_files_test)
  add_test(NAME vibevoice_asr.model_files COMMAND vibevoice_model_files_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/vibevoice/fixtures/config.json"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/vibevoice/fixtures/generation_config.json")
  set_tests_properties(vibevoice_asr.model_files PROPERTIES
    LABELS "vibevoice-asr;cpu")
endif()

gufo_extension_target(
  NAME vibevoice_dflash_test
  SOURCES tests/vibevoice/dflash_test.cpp src/vibevoice/dflash_model.cpp
    src/vibevoice/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET vibevoice_dflash_test)
  add_test(NAME vibevoice_asr.dflash COMMAND vibevoice_dflash_test)
  set_tests_properties(vibevoice_asr.dflash PROPERTIES
    LABELS "vibevoice-asr;cpu;speculation")
endif()

# Needs the model snapshot: GUFO_VIBEVOICE_MODEL=<snapshot>, else skipped (77).
gufo_extension_target(
  NAME vibevoice_tokenizer_test
  SOURCES tests/vibevoice/tokenizer_test.cpp src/vibevoice/model_files.cpp
    src/vibevoice/tokenizer.cpp src/common/qwen_tokenizer.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core ICU::uc
)
if(TARGET vibevoice_tokenizer_test)
  add_test(NAME vibevoice_asr.tokenizer COMMAND vibevoice_tokenizer_test
    --from-env "${GUFO_EXTENSION_BUILD_ROOT}/tests/vibevoice/fixtures/prompts.json")
  set_tests_properties(vibevoice_asr.tokenizer PROPERTIES
    LABELS "vibevoice-asr;cpu;tokenizer" SKIP_RETURN_CODE 77)
endif()

# dots.scribe CPU tests. config reads the checkpoint configs copied under
# tests/dots/fixtures; the others read GUFO_DOTS_MINI_MODEL and
# GUFO_DOTS_OMNI_MODEL (checkpoint directories) and skip (77) when unset.
set(_dots_cpu_sources
  src/common/qwen_tokenizer.cpp src/dots/config.cpp src/dots/tokenizer.cpp
  src/dots/prompt.cpp src/dots/selector.cpp src/dots/transcript.cpp)
foreach(_dots_test IN ITEMS config tokenizer prompt selector transcript)
  gufo_extension_target(
    NAME dots_${_dots_test}_test
    SOURCES tests/dots/${_dots_test}_test.cpp ${_dots_cpu_sources}
    LINK_LIBRARIES gufo_ext_runtime gufo_ext_core ICU::uc
  )
  if(TARGET dots_${_dots_test}_test)
    add_test(NAME vibevoice_asr.dots_${_dots_test} COMMAND dots_${_dots_test}_test
      "${GUFO_EXTENSION_BUILD_ROOT}/tests/dots/fixtures")
    set_tests_properties(vibevoice_asr.dots_${_dots_test} PROPERTIES
      LABELS "vibevoice-asr;cpu;dots" SKIP_RETURN_CODE 77)
  endif()
endforeach()

# GPU operator test: compares the eager, math and AOTriton attention paths
# against an analytical BF16 reference. No model is loaded.
gufo_extension_target(
  NAME vibevoice_attention_modes_test
  SOURCES tests/vibevoice/attention_modes_test.cpp
  LINK_LIBRARIES gufo_vibevoice_asr_hip
    gufo_ext_runtime gufo_ext_core gufo_ext_hip
    hip::host roc::hipblas roc::hipblaslt
)
if(TARGET vibevoice_attention_modes_test)
  target_compile_definitions(vibevoice_attention_modes_test PRIVATE ENGINE_ENABLE_HIP=1)
  # Its analytical reference uses HIP's BF16 conversion operators, which are
  # available under the HIP compiler rather than the host GNU facade.
  set_source_files_properties(
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/vibevoice/attention_modes_test.cpp"
    PROPERTIES LANGUAGE HIP)
  set_target_properties(vibevoice_attention_modes_test PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  add_test(NAME vibevoice_asr.attention_modes
    COMMAND vibevoice_attention_modes_test --gpu-test)
  set_tests_properties(vibevoice_asr.attention_modes PROPERTIES
    LABELS "vibevoice-asr;gpu" SKIP_RETURN_CODE 77)
endif()

# GPU diagnostics, run by hand with model files (docs/QUALITY.md "Reproduce").
# Neither is a ctest test, and neither is installed.
foreach(_vibevoice_tool IN ITEMS dflash_runtime_test component_trace)
  gufo_extension_target(
    NAME vibevoice_${_vibevoice_tool}
    SOURCES tests/vibevoice/${_vibevoice_tool}.cpp
    LINK_LIBRARIES gufo_vibevoice_asr_hip
      gufo_ext_runtime gufo_ext_core gufo_ext_hip
      hip::host roc::hipblas roc::hipblaslt
  )
  if(TARGET vibevoice_${_vibevoice_tool})
    target_compile_definitions(vibevoice_${_vibevoice_tool} PRIVATE ENGINE_ENABLE_HIP=1)
  endif()
endforeach()

# dots.scribe GPU diagnostics, run by hand with model files; not ctest tests.
foreach(_dots_tool IN ITEMS encoder_trace decoder_trace)
  gufo_extension_target(
    NAME dots_${_dots_tool}
    SOURCES tests/dots/${_dots_tool}.cpp
    LINK_LIBRARIES gufo_vibevoice_asr_hip
      gufo_ext_runtime gufo_ext_core gufo_ext_hip
      hip::host roc::hipblas roc::hipblaslt
  )
  if(TARGET dots_${_dots_tool})
    target_compile_definitions(dots_${_dots_tool} PRIVATE ENGINE_ENABLE_HIP=1)
  endif()
endforeach()
