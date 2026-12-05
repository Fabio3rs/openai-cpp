#include <CurlHttpRequest.hpp>
#include <openai/openai.hpp>

#if defined(EXPECT_CPPREQUESTS_JSON) && !defined(CPPREQUEST_ENABLE_NLOHMANN_JSON)
#error "The SDK must preserve JSON support on the consumer's cpprequests target"
#endif

int main() {
    CurlHttpRequest request;
    request.setHeaders({{"Accept", "application/json"}});
    const openai::Json payload = {{"model", "test"}};
    return payload.at("model") == "test" ? 0 : 1;
}
