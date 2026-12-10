include(CMakePackageConfigHelpers)

set(cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/openai-cpp")
set(pc_dir "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
set(module_dir "${CMAKE_INSTALL_DATADIR}/openai-cpp/modules")
set(doc_dir "${CMAKE_INSTALL_DATADIR}/doc/openai-cpp")

install(TARGETS openai-cpp EXPORT openai-cppTargets)
install(EXPORT openai-cppTargets NAMESPACE openai:: DESTINATION "${cmake_dir}")
install(FILES include/openai/openai.hpp
    "${CMAKE_CURRENT_BINARY_DIR}/generated/openai/openai_config.hpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/openai")
if(NOT OPENAI_CPP_USE_EXTERNAL_JSON)
    install(FILES include/openai/nlohmann/json.hpp
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/openai/nlohmann")
endif()

configure_package_config_file(cmake/openai-cppConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/openai-cppConfig.cmake"
    INSTALL_DESTINATION "${cmake_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/openai-cppConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/openai-cppConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/openai-cppConfigVersion.cmake" DESTINATION "${cmake_dir}")

function(openai_cpp_relative_install_path result from to)
    if(IS_ABSOLUTE "${from}")
        set(from_dir "${from}")
    else()
        set(from_dir "${CMAKE_INSTALL_PREFIX}/${from}")
    endif()
    if(IS_ABSOLUTE "${to}")
        set(path "${to}")
    elseif(IS_ABSOLUTE "${from}")
        set(path "${CMAKE_INSTALL_PREFIX}/${to}")
    else()
        file(RELATIVE_PATH path "${from_dir}" "${CMAKE_INSTALL_PREFIX}/${to}")
    endif()
    set(${result} "${path}" PARENT_SCOPE)
endfunction()

set(pc_modules "")
set(pc_json "")
if(OPENAI_CPP_USE_EXTERNAL_JSON)
    set(pc_json ", nlohmann_json")
endif()
if(IS_ABSOLUTE "${pc_dir}")
    set(pc_prefix "${CMAKE_INSTALL_PREFIX}")
else()
    openai_cpp_relative_install_path(pc_up "${pc_dir}" "")
    string(REGEX REPLACE "/$" "" pc_up "${pc_up}")
    set(pc_prefix "\${pcfiledir}/${pc_up}")
endif()
foreach(kind IN ITEMS INCLUDEDIR LIBDIR DATADIR)
    string(TOLOWER "${kind}" key)
    set(pc_${key} "${CMAKE_INSTALL_${kind}}")
    if(NOT IS_ABSOLUTE "${pc_${key}}")
        set(pc_${key} "\${prefix}/${pc_${key}}")
    endif()
endforeach()

if(OPENAI_CPP_BUILD_MODULES)
    install(TARGETS openai-cpp-modules EXPORT openai-cppModulesTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET cxx_modules DESTINATION "${module_dir}")
    install(EXPORT openai-cppModulesTargets NAMESPACE openai:: DESTINATION "${cmake_dir}"
        CXX_MODULES_DIRECTORY cxx-modules)

    openai_cpp_relative_install_path(manifest_source "${CMAKE_INSTALL_LIBDIR}"
        "${module_dir}/openai.cppm")
    string(REPLACE "\\" "\\\\" manifest_source "${manifest_source}")
    string(REPLACE "\"" "\\\"" manifest_source "${manifest_source}")
    configure_file(cmake/openai-cpp.modules.json.in openai-cpp.modules.json @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/openai-cpp.modules.json"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    set(pc_module_dir "${module_dir}")
    if(NOT IS_ABSOLUTE "${module_dir}")
        set(pc_module_dir "${pc_datadir}/openai-cpp/modules")
    endif()
    set(pc_modules "cxx_module_dir=${pc_module_dir}
cxx_modules=openai
cxx_module_openai=\${cxx_module_dir}/openai.cppm
cxx_modules_manifest=\${libdir}/openai-cpp.modules.json
")
endif()
configure_file(cmake/openai-cpp.pc.in openai-cpp.pc @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/openai-cpp.pc" DESTINATION "${pc_dir}")

configure_file(cmake/dependencies.json.in openai-cpp.dependencies.json @ONLY)
install(FILES LICENSE.md README.md "${CMAKE_CURRENT_BINARY_DIR}/openai-cpp.dependencies.json"
    DESTINATION "${doc_dir}")
if(OPENAI_CPP_IS_TOP_LEVEL)
    include(cmake/OpenAICppPackaging.cmake)
endif()
