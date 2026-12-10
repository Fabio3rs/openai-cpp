function(openai_cpp_checkout_revision directory output)
    if(EXISTS "${directory}/.git")
        execute_process(COMMAND git -C "${directory}" rev-parse HEAD
            OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(revision MATCHES "^[0-9a-f]+$")
            set(${output} "${revision}" PARENT_SCOPE)
        endif()
    endif()
endfunction()

function(openai_cpp_resolve_cpprequests)
    if(TARGET cpprequests::cpprequests)
        set(OPENAI_CPP_CPPREQUESTS_PROVIDER target PARENT_SCOPE)
        message(STATUS "openai-cpp: using existing cpprequests target")
        return()
    endif()

    foreach(option IN ITEMS ENABLE_POCO ENABLE_JSON BUILD_TESTS BUILD_EXAMPLES ENABLE_SANITIZERS)
        if(NOT DEFINED CPPREQUESTS_${option})
            set(CPPREQUESTS_${option} OFF)
        endif()
    endforeach()

    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
        set(system_arg SYSTEM)
    endif()

    if(NOT OPENAI_CPP_CPPREQUESTS_SOURCE_DIR STREQUAL "")
        get_filename_component(source_dir "${OPENAI_CPP_CPPREQUESTS_SOURCE_DIR}"
            ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        if(NOT EXISTS "${source_dir}/CMakeLists.txt" OR
           IS_DIRECTORY "${source_dir}/CMakeLists.txt")
            message(FATAL_ERROR
                "OPENAI_CPP_CPPREQUESTS_SOURCE_DIR must point to a cpprequests checkout: ${source_dir}")
        endif()
        add_subdirectory("${source_dir}" "${CMAKE_CURRENT_BINARY_DIR}/cpprequests" ${system_arg})
        if(NOT TARGET cpprequests::cpprequests)
            message(FATAL_ERROR
                "OPENAI_CPP_CPPREQUESTS_SOURCE_DIR did not provide cpprequests::cpprequests: ${source_dir}")
        endif()
        openai_cpp_checkout_revision("${source_dir}" revision)
        set(OPENAI_CPP_CPPREQUESTS_REVISION "${revision}" PARENT_SCOPE)
        set(OPENAI_CPP_CPPREQUESTS_PROVIDER source PARENT_SCOPE)
        message(STATUS "openai-cpp: using cpprequests source at ${source_dir}")
        return()
    endif()

    if(OPENAI_CPP_FIND_CPPREQUESTS)
        find_package(cpprequests CONFIG QUIET)
        if(TARGET cpprequests::cpprequests)
            set(OPENAI_CPP_CPPREQUESTS_PROVIDER package PARENT_SCOPE)
            set(OPENAI_CPP_CPPREQUESTS_VERSION "${cpprequests_VERSION}" PARENT_SCOPE)
            message(STATUS "openai-cpp: using cpprequests from find_package")
            return()
        endif()
    endif()

    if(OPENAI_CPP_FETCH_CPPREQUESTS)
        include(FetchContent)
        FetchContent_Declare(cpprequests
            GIT_REPOSITORY https://github.com/Fabio3rs/cpprequests.git
            GIT_TAG 57861273d92e2d678349cc6a7a94aeec632d5e5c
            ${system_arg})
        FetchContent_MakeAvailable(cpprequests)
        if(TARGET cpprequests::cpprequests)
            set(OPENAI_CPP_CPPREQUESTS_PROVIDER fetchcontent PARENT_SCOPE)
            FetchContent_GetProperties(cpprequests SOURCE_DIR source_dir)
            openai_cpp_checkout_revision("${source_dir}" revision)
            set(OPENAI_CPP_CPPREQUESTS_REVISION "${revision}" PARENT_SCOPE)
            message(STATUS "openai-cpp: using cpprequests from FetchContent")
            return()
        endif()
    endif()

    message(FATAL_ERROR
        "Unable to resolve cpprequests. Provide cpprequests::cpprequests, "
        "set OPENAI_CPP_CPPREQUESTS_SOURCE_DIR, install the cpprequests CMake "
        "package and enable OPENAI_CPP_FIND_CPPREQUESTS, or explicitly enable "
        "OPENAI_CPP_FETCH_CPPREQUESTS.")
endfunction()
