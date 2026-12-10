from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.scm import Git


class CppRequestsConan(ConanFile):
    name = "cpprequests"
    version = "0.1.0"
    package_type = "static-library"
    license = "MIT"
    url = "https://github.com/Fabio3rs/cpprequests"
    settings = "os", "arch", "compiler", "build_type"

    def requirements(self):
        self.requires("libcurl/8.14.1", transitive_headers=True, transitive_libs=True)

    def validate(self):
        check_min_cppstd(self, 20)

    def layout(self):
        cmake_layout(self, src_folder="src")

    def source(self):
        git = Git(self, folder=self.source_folder)
        git.clone(url=self.url, target=".")
        git.checkout("57861273d92e2d678349cc6a7a94aeec632d5e5c")

    def generate(self):
        deps = CMakeDeps(self)
        # cpprequests accepts curl >= 7.85, including the curl 8.x series.
        deps.set_property("libcurl", "cmake_config_version_compat", "AnyNewerVersion")
        deps.generate()
        toolchain = CMakeToolchain(self)
        for option in ("ENABLE_JSON", "ENABLE_POCO", "ENABLE_SANITIZERS",
                       "BUILD_TESTS", "BUILD_EXAMPLES"):
            toolchain.cache_variables[f"CPPREQUESTS_{option}"] = False
        toolchain.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        CMake(self).install()

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "cpprequests")
        self.cpp_info.set_property("cmake_target_name", "cpprequests::cpprequests")
        self.cpp_info.includedirs = ["include/cpprequests"]
        self.cpp_info.libs = ["cpprequests"]
