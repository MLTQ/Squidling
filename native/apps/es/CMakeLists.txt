# squidling-es: Evolution Strategies (arXiv:2509.24372 + EGGROLL) inference-only RLVR trainer worker.
if(TARGET ingine_model)
  add_executable(squidling-es main.cpp)
  ingine_internal_includes(squidling-es)
  target_compile_definitions(squidling-es PRIVATE INGINE_REPO_DIR="${PROJECT_SOURCE_DIR}/..")
  target_link_libraries(squidling-es PRIVATE ingine_model ingine_serve ingine_text ingine_utf8proc CUDA::cudart)
else()
  message(STATUS "squidling-es: ingine_model not in this tree; skipped")
endif()
