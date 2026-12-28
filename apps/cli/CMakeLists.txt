add_executable(agserve-cli
    main.cpp
)
target_include_directories(agserve-cli PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../core/include"
)
target_link_libraries(agserve-cli PRIVATE agserve_runtime)
target_compile_options(agserve-cli PRIVATE -Wall -Wextra)

set_target_properties(agserve-cli PROPERTIES OUTPUT_NAME agserve)
