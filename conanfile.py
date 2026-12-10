from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


class OpenAICppConan(ConanFile):
    name = "openai-cpp"
    version = "0.1.0"
    package_type = "header-library"
    license = "MIT"
    url = "https://github.com/Fabio3rs/openai-cpp"
    description = "C++ client library for the OpenAI API"
    settings = "os", "arch", "compiler", "build_type"
    options = {"json": ["external", "bundled"]}
    default_options = {"json": "external"}
    exports_sources = "CMakeLists.txt", "cmake/*", "include/*", "LICENSE.md", "README.md"

    def requirements(self):
        self.requires("cpprequests/0.1.0", transitive_headers=True, transitive_libs=True)
        if self.options.json == "external":
            self.requires("nlohmann_json/3.12.0", transitive_headers=True)

    def validate(self):
        check_min_cppstd(self, 20)

    def layout(self):
        cmake_layout(self)

    def generate(self):
        CMakeDeps(self).generate()
        toolchain = CMakeToolchain(self)
        toolchain.cache_variables["OPENAI_CPP_JSON_POLICY"] = str(self.options.json)
        toolchain.generate()

    def package(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.install()

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "openai-cpp")
        self.cpp_info.set_property("cmake_target_name", "openai::openai-cpp")
        self.cpp_info.bindirs = []
        self.cpp_info.libdirs = []
