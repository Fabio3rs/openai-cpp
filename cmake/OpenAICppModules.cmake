if(CMAKE_VERSION VERSION_LESS 3.28 OR NOT CMAKE_GENERATOR MATCHES "Ninja|Visual Studio")
    message(FATAL_ERROR "OPENAI_CPP_BUILD_MODULES requires CMake 3.28+ and Ninja or Visual Studio")
endif()

add_library(openai-cpp-modules STATIC)
add_library(openai::modules ALIAS openai-cpp-modules)
set_target_properties(openai-cpp-modules PROPERTIES
    EXPORT_NAME modules
    CXX_SCAN_FOR_MODULES ON)
target_sources(openai-cpp-modules PUBLIC FILE_SET cxx_modules TYPE CXX_MODULES
    BASE_DIRS "${PROJECT_SOURCE_DIR}/modules"
    FILES "${PROJECT_SOURCE_DIR}/modules/openai.cppm")
target_link_libraries(openai-cpp-modules PUBLIC openai-cpp)
