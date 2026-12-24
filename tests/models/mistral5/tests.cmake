ninfer_add_test(ninfer_embedding_rows_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_embedding_rows.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_mistral5_wide_decode_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_decode_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_wide_decode_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_mistral5_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp" "${CMAKE_CURRENT_LIST_DIR}/test_fp8_rows.cu"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_mistral5_lora_loader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_loader.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_mistral5_frontend_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mistral5_frontend.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)

ninfer_add_test(ninfer_mistral5_tekken_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tekken.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)

ninfer_add_test(ninfer_pal2_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_pal2.cu"
  LIBRARIES ninfer_model_runtime ninfer_core)
set_tests_properties(ninfer_pal2_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_engram_graft_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_graft.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core ninfer_text ninfer::json)
set_tests_properties(ninfer_mistral5_engram_graft_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_engram_graft_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_graft_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)
set_tests_properties(ninfer_mistral5_engram_graft_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_engram_graft_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_graft_cuda.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core ninfer_text ninfer::json)
set_tests_properties(ninfer_mistral5_engram_graft_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_shared_prompt_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shared_prompt_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_shared_prompt_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_branches_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_branches_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_branches_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_engine_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES ninfer::engine ninfer::json)
set_tests_properties(ninfer_mistral5_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_prompt_span_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_prompt_span_real_test PROPERTIES SKIP_RETURN_CODE 77)
