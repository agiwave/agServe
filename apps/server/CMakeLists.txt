add_executable(agserve-server
    main.cpp
    json.cpp
    util.cpp
    http.cpp
    metrics.cpp
    model_manager.cpp
    chat_template.cpp
    api_common.cpp
    api_openai.cpp
    api_anthropic.cpp
    api_ollama.cpp
    api_admin.cpp
    static_site.cpp
)

target_include_directories(agserve-server PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../core/include"
)
target_link_libraries(agserve-server PRIVATE agserve_runtime)
target_compile_options(agserve-server PRIVATE -Wall -Wextra)
set_target_properties(agserve-server PROPERTIES
    OUTPUT_NAME agserve-server
)

# Ship the built Vue console next to the server when present.
set(AGSERVE_CONSOLE_DIST "${CMAKE_CURRENT_SOURCE_DIR}/../console/dist")
if(EXISTS "${AGSERVE_CONSOLE_DIST}/index.html")
    add_custom_command(TARGET agserve-server POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${CMAKE_BINARY_DIR}/console"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${AGSERVE_CONSOLE_DIST}" "${CMAKE_BINARY_DIR}/console"
        COMMENT "Copying console dist to build/console"
    )
endif()
