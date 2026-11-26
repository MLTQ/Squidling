add_library(ingine_kernels_sidecar STATIC sidecar.cu)
target_include_directories(ingine_kernels_sidecar PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ingine_kernels_sidecar PUBLIC ingine_core ingine_kernels_common)
set_target_properties(ingine_kernels_sidecar PROPERTIES
  CUDA_ARCHITECTURES "75;${CMAKE_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(ingine_kernels_sidecar PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
