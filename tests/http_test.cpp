#include <openai/openai.hpp>

#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>

using namespace std::chrono_literals;

void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main(int argc, char **argv) try {
    check(argc == 4, "expected mock port, sample filename, and unavailable port");
    const std::string address = std::string{"127.0.0.1:"} + argv[1] + "/v1/";
    openai::OpenAI sdk{"test-key", "", true, "http://" + address};
    check(sdk.get("models").at("auth") == "Bearer test-key", "bearer authentication");
    check(sdk.del("files/example").at("method") == "DELETE", "DELETE");
    try {
        (void)sdk.get("limited");
        check(false, "expected HTTP error");
    } catch (const openai::HttpError &error) {
        check(error.status == 429 && error.retry_after_seconds == 7 &&
              !error.raw_headers.empty() &&
              error.body.find("limited") != std::string::npos, "HTTP error metadata");
    }
    const openai::Json payload = {{"model", "mock"}, {"input", "test"}};
    check(sdk.embedding.create(payload).at("received") == payload, "embeddings POST");
    check(sdk.post("chat/completions", payload).at("received") == payload, "chat POST");
    sdk.setMultiformPart({"file", argv[2]}, {{"purpose", "fine-tune"}});
    check(sdk.post("files", std::string{}, "multipart/form-data").at("valid") == true,
          "multipart binary body and metadata");
    check(sdk.file.upload({{"file", argv[2]}, {"purpose", "fine-tune"}}).at("valid") == true,
          "file upload endpoint");
    using namespace CurlRequestArgs;
    const auto memory = Memory{"file", {'A', 0, 255, 'B'}, "sample.bin", "application/octet-stream"};
    check(sdk.postMultipart("files", Multipart{Field{"purpose", "fine-tune"}, memory})
              .at("valid") == true, "multipart from memory");

    int events = 0;
    bool done = false;
    std::optional<openai::StreamError> failure;
    openai::ChatStreamCallbacks cb;
    cb.on_data = [&](const openai::Json &chunk) {
        check(chunk.at("value") == 7, "fragmented SSE payload");
        ++events;
        return openai::StreamControl::Continue;
    };
    cb.on_done = [&] { done = true; };
    cb.on_error = [&](const openai::StreamError &error) { failure = error; };
    const auto stream = [&](std::string scenario) {
        events = 0;
        done = false;
        failure.reset();
        sdk.stream("chat/completions", {{"model", std::move(scenario)}, {"stream", true}}, cb);
    };
    stream("ok");
    check(events == 1 && done && !failure, "normal SSE completion");
    stream("null_error");
    check(events == 1 && done && !failure, "null error field is data");
    stream("eof");
    check(events == 1 && !done && failure && !failure->cancelled, "premature EOF");
    stream("partial");
    check(!done && failure && failure->partial, "partial transfer");
    for (const auto *code : {"401", "429", "500"}) {
        stream(code);
        check(!done && failure && failure->http_code == std::stoi(code) &&
              failure->retry_after_seconds == 7 &&
              failure->raw_body.find("mock failure") != std::string::npos, "HTTP error context");
    }

    std::stop_source stopped;
    stopped.request_stop();
    cb.stop_token = stopped.get_token();
    stream("idle");
    check(!done && failure && failure->cancelled && failure->http_code == 0, "pre-cancelled");
    std::stop_source stop_while_idle;
    cb.stop_token = stop_while_idle.get_token();
    std::jthread cancel{[&] {
        std::this_thread::sleep_for(100ms);
        stop_while_idle.request_stop();
    }};
    stream("idle");
    check(!done && failure && failure->cancelled, "cancelled while idle");
    cancel.join();
    cb.stop_token = {};
    cb.control = [&] {
        return stop_while_idle.stop_requested() ? openai::StreamControl::Stop
                                                : openai::StreamControl::Continue;
    };
    stop_while_idle = std::stop_source{};
    std::jthread legacy_cancel{[&] {
        std::this_thread::sleep_for(100ms);
        stop_while_idle.request_stop();
    }};
    stream("idle");
    check(!done && failure && failure->cancelled, "legacy control cancels while idle");
    cb.control = {};

    const auto on_data = cb.on_data;
    cb.on_data = [](const openai::Json &) { return openai::StreamControl::Stop; };
    stream("ok");
    check(!done && failure && failure->cancelled, "callback cancellation");
    cb.on_data = on_data;

    cb.on_data = [](const openai::Json &) -> openai::StreamControl {
        throw std::runtime_error("callback failure");
    };
    stream("ok");
    check(!done && failure && failure->message == "callback failure", "callback exception");
    cb.on_data = on_data;

    sdk.setTimeouts(500ms, 100ms);
    stream("idle");
    check(!done && failure && failure->transport_category == TransportErrorCategory::Timeout,
          "timeout category");
    sdk.setTimeouts(500ms, 2s);
    sdk.setBaseUrl("https://" + address);
    stream("ok");
    check(!done && failure && failure->transport_category == TransportErrorCategory::Tls,
          "TLS category");
    sdk.setBaseUrl(std::string{"http://127.0.0.1:"} + argv[3] + "/v1/");
    stream("ok");
    check(!done && failure && failure->transport_category == TransportErrorCategory::Connection,
          "connection error category");
    sdk.setBaseUrl("http://" + address);
    stream("ok");
    check(events == 1 && done && !failure, "reuse after failure");

    std::vector<std::string> types;
    cb.on_data = [&](const openai::Json &event) {
        check(!done, "Responses data arrives before completion");
        types.push_back(event.at("type").get<std::string>());
        return openai::StreamControl::Continue;
    };
    const auto stream_responses = [&](const std::string &scenario) {
        types.clear();
        done = false;
        failure.reset();
        sdk.stream("responses", {{"model", scenario}, {"stream", true}}, cb);
    };
    stream_responses("completed");
    check(done && !failure && types == std::vector<std::string>{
              "response.custom_tool_call_input.delta", "response.completed"},
          "Responses completion without [DONE]");
    for (const auto &[scenario, message] : {
             std::pair{"failed", "response.failed: model failed"},
             std::pair{"incomplete", "response.incomplete: max_output_tokens"},
             std::pair{"error", "stream failure"},
             std::pair{"eof", "OpenAI stream ended before a terminal Responses event"},
             std::pair{"marker_only", "OpenAI stream ended before a terminal Responses event"}}) {
        stream_responses(scenario);
        check(!done && failure && failure->message == message && failure->partial &&
                  !failure->cancelled && failure->http_code == 200 && types.size() == 1,
              "Responses failure or missing terminal event");
        if (std::string_view{scenario} == "failed" || std::string_view{scenario} == "incomplete") {
            check(openai::Json::parse(failure->raw_body).at("response").is_object(),
                  "Responses terminal error preserves payload");
        }
    }
    cb.on_data = [](const openai::Json &event) {
        return event.at("type") == "response.completed"
            ? openai::StreamControl::Stop : openai::StreamControl::Continue;
    };
    stream_responses("completed");
    check(!done && failure && failure->cancelled, "Responses completion callback cancellation");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
