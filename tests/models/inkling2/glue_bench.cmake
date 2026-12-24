ninfer_add_test(ninfer_inkling2_glue_bench_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/glue_bench_test.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_inkling2_glue_bench_test PROPERTIES SKIP_RETURN_CODE 77)
