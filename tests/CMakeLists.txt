add_executable(test_modules test_modules.cpp)
target_link_libraries(test_modules PRIVATE agserve_runtime)
target_compile_options(test_modules PRIVATE -Wall -Wextra)
add_test(NAME Modules COMMAND test_modules)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_engine_e2e.cpp")
    add_executable(test_engine_e2e test_engine_e2e.cpp)
    target_link_libraries(test_engine_e2e PRIVATE agserve_runtime)
    target_compile_options(test_engine_e2e PRIVATE -Wall -Wextra)
    add_test(NAME EngineE2E COMMAND test_engine_e2e)
    set_tests_properties(EngineE2E PROPERTIES
        ENVIRONMENT "AGSERVE_TEST_MODEL=${CMAKE_CURRENT_SOURCE_DIR}/../models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
endif()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME ServerE2E
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_server.py
            --server $<TARGET_FILE:agserve-server>
            --model ${CMAKE_CURRENT_SOURCE_DIR}/../models/qwen2.5-0.5b-instruct-q4_k_m.gguf
            --console ${CMAKE_BINARY_DIR}/console)
    set_tests_properties(ServerE2E PROPERTIES TIMEOUT 240)
endif()
