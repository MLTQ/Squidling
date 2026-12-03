add_library(ingine_modality_bus STATIC modality_bus.cu)
ingine_internal_includes(ingine_modality_bus)
target_include_directories(ingine_modality_bus PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ingine_modality_bus PUBLIC ingine_core nlohmann_json::nlohmann_json CUDA::cudart CUDA::cublas)
set_target_properties(ingine_modality_bus PROPERTIES
  CUDA_ARCHITECTURES "75;${CMAKE_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(ingine_modality_bus PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)

add_library(ingine_model STATIC
  weights.cpp
  state.cpp
  decoder.cpp
  runtime.cpp
  generator.cpp
  tap_stream.cpp
  model_kernels.cu
  es_engine.cu
  fp_solve.cu
)
# prefill (package Prefill) and the speculative loop (package Spec)
foreach(src prefill.cpp drafter.cpp spec.cpp)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${src})
    target_sources(ingine_model PRIVATE ${src})
  endif()
endforeach()
ingine_cuda_target(ingine_model)
ingine_internal_includes(ingine_model)
target_include_directories(ingine_model PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ingine_model PUBLIC
  ingine_core
  ingine_modality_bus
  ingine_kernels_dense
  ingine_kernels_moe
  ingine_kernels_attn
  ingine_kernels_head
  nlohmann_json::nlohmann_json
  CUDA::cudart
  CUDA::cublas
  CUDA::cusolver)
foreach(area prefill draft sidecar)
  if(TARGET ingine_kernels_${area})
    target_link_libraries(ingine_model PUBLIC ingine_kernels_${area})
  endif()
endforeach()
# the vision tower (image input); its matrix products use the prefill GEMM
if(TARGET ingine_kernels_vision AND TARGET ingine_kernels_prefill AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/vision.cpp)
  target_sources(ingine_model PRIVATE vision.cpp)
  target_link_libraries(ingine_model PUBLIC ingine_kernels_vision)
endif()
