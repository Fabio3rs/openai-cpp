#include <openai/openai.hpp>

#include <iostream>
#include <string>

int main() {
    // Requires OPENAI_API_KEY (and optionally OPENAI_API_BASE) in the env.
    openai::start();

    nlohmann::json request = {
        {"model", "gpt-4.1-mini"},
        {"messages",
         {{{"role", "user"},
           {"content", "Stream a short paragraph about SSE;"}}}},
        {"stream", true},
        {"stream_options", {
            {"include_usage", true}
        }}
    };

    std::string assembled;

    openai::chat().stream(
        request,
        openai::ChatStreamCallbacks{
            // on_data
            [&](const nlohmann::json &chunk) -> openai::StreamControl {
                std::cout << std::endl
                          << "chunk: " << chunk.dump(2) << std::endl;
                if (!chunk.contains("choices") ||
                    !chunk["choices"].is_array() || chunk["choices"].empty()) {
                    return openai::StreamControl::Continue;
                }
                const auto &delta = chunk["choices"][0]["delta"];
                if (delta.contains("content") && delta["content"].is_string()) {
                    const auto piece = delta["content"].get<std::string>();
                    assembled += piece;
                    std::cout << piece << std::flush;
                }
                return openai::StreamControl::Continue;
            },
            // on_done
            [&] { std::cout << "\n\nFull message: " << assembled << "\n"; },
            // on_error
            [](const openai::StreamError &err) {
                std::cerr << "\n[stream error] " << err.message << "\n";
            },
            // control hook (not used here)
            {}});

    return 0;
}
