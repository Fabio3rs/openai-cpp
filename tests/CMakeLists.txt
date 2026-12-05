find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_executable(openai_http_test http_test.cpp)
target_link_libraries(openai_http_test PRIVATE openai::openai-cpp)
add_test(NAME openai.http
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/mock_http.py"
        "$<TARGET_FILE:openai_http_test>")
set_tests_properties(openai.http PROPERTIES TIMEOUT 30)
