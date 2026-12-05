cmake_minimum_required(VERSION 3.18)
project(openai-cpp LANGUAGES CXX)

option(OPENAI_CPP_BUILD_EXAMPLES "Build OpenAI C++ examples" OFF)
option(OPENAI_CPP_BUILD_TESTS "Build OpenAI C++ integration tests" OFF)
option(OPENAI_CPP_FIND_CPPREQUESTS "Look for an installed cpprequests package" ON)
option(OPENAI_CPP_FETCH_CPPREQUESTS "Allow FetchContent to resolve cpprequests" OFF)
if(NOT DEFINED OPENAI_CPP_CPPREQUESTS_SOURCE_DIR)
    set(OPENAI_CPP_CPPREQUESTS_SOURCE_DIR "" CACHE PATH "External cpprequests source checkout")
endif()

include(cmake/ResolveCppRequests.cmake)
openai_cpp_resolve_cpprequests()

add_library(openai-cpp INTERFACE)
add_library(openai::openai-cpp ALIAS openai-cpp)

target_link_libraries(openai-cpp INTERFACE cpprequests::cpprequests)
if(TARGET nlohmann_json::nlohmann_json)
    target_link_libraries(openai-cpp INTERFACE nlohmann_json::nlohmann_json)
endif()

target_compile_features(openai-cpp INTERFACE cxx_std_20)

target_include_directories(
    openai-cpp
    SYSTEM INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(OPENAI_CPP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(OPENAI_CPP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
