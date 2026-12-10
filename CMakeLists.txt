cmake_minimum_required(VERSION 3.18)
project(openai-cpp VERSION 0.1.0
    DESCRIPTION "C++ client library for the OpenAI API"
    HOMEPAGE_URL "https://github.com/Fabio3rs/openai-cpp"
    LANGUAGES CXX)

include(GNUInstallDirs)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(OPENAI_CPP_IS_TOP_LEVEL ON)
else()
    set(OPENAI_CPP_IS_TOP_LEVEL OFF)
endif()

option(OPENAI_CPP_INSTALL "Generate openai-cpp install rules" ${OPENAI_CPP_IS_TOP_LEVEL})
option(OPENAI_CPP_BUILD_MODULES "Build the openai named module" OFF)

option(OPENAI_CPP_BUILD_EXAMPLES "Build OpenAI C++ examples" OFF)
option(OPENAI_CPP_BUILD_TESTS "Build OpenAI C++ integration tests" OFF)
option(OPENAI_CPP_FIND_CPPREQUESTS "Look for an installed cpprequests package" ON)
option(OPENAI_CPP_FETCH_CPPREQUESTS "Allow FetchContent to resolve cpprequests" OFF)
if(NOT DEFINED OPENAI_CPP_CPPREQUESTS_SOURCE_DIR)
    set(OPENAI_CPP_CPPREQUESTS_SOURCE_DIR "" CACHE PATH "External cpprequests source checkout")
endif()

include(cmake/ResolveCppRequests.cmake)
openai_cpp_resolve_cpprequests()

include(cmake/OpenAICppJson.cmake)

add_library(openai-cpp INTERFACE)
add_library(openai::openai-cpp ALIAS openai-cpp)

# Installed consumers resolve dependencies from their own package graph.
target_link_libraries(openai-cpp INTERFACE
    "$<BUILD_INTERFACE:cpprequests::cpprequests>"
    "$<INSTALL_INTERFACE:$<1:cpprequests::cpprequests>>")
if(OPENAI_CPP_USE_EXTERNAL_JSON)
    target_link_libraries(openai-cpp INTERFACE
        "$<BUILD_INTERFACE:nlohmann_json::nlohmann_json>"
        "$<INSTALL_INTERFACE:$<1:nlohmann_json::nlohmann_json>>")
endif()

target_compile_features(openai-cpp INTERFACE cxx_std_20)

target_include_directories(
    openai-cpp
    SYSTEM INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(OPENAI_CPP_BUILD_MODULES)
    include(cmake/OpenAICppModules.cmake)
endif()
if(OPENAI_CPP_INSTALL)
    include(cmake/OpenAICppInstall.cmake)
endif()

if(OPENAI_CPP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(OPENAI_CPP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
