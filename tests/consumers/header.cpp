#include <openai/openai.hpp>

#include <sstream>

int main() {
    auto &sdk = openai::start("test-token");
    std::ostringstream output;
    auto *previous = std::cout.rdbuf(output.rdbuf());
    sdk.debug();
    std::cout.rdbuf(previous);
    return output.str() != "[redacted]\n" || openai::Json{{"available", true}}.dump().empty();
}
