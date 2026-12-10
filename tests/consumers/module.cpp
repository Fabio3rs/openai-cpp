#include <string>

import openai;

int main() {
    openai::OpenAI &sdk = openai::start("test-token");
    openai::CategoryChat &chat = openai::chat();
    openai::ChatStreamCallbacks callbacks;
    callbacks.on_data = [](const openai::Json &) { return openai::StreamControl::Continue; };
    callbacks.on_error = [](const openai::StreamError &) {};
    const openai::Json payload{{"available", true}};
    return &sdk != &openai::instance() || &chat != &sdk.chat ||
           payload.dump() != std::string{"{\"available\":true}"};
}
