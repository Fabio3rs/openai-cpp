// The MIT License (MIT)
//
// Copyright (c) 2023 Olrea, Florian Dang
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef OPENAI_HPP_
#define OPENAI_HPP_

#include <cstdio>
#if OPENAI_VERBOSE_OUTPUT
#pragma message("OPENAI_VERBOSE_OUTPUT is ON")
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if __has_include(<openai/openai_config.hpp>)
#include <openai/openai_config.hpp>
#endif
#include <CurlHttpRequest.hpp>

#if defined(OPENAI_CPP_USE_EXTERNAL_JSON)
#if OPENAI_CPP_USE_EXTERNAL_JSON
#include <nlohmann/json.hpp>
#else
#if defined(CPPREQUEST_ENABLE_NLOHMANN_JSON)
#error "Bundled OpenAI JSON requires cpprequests built without nlohmann/json"
#endif
#include "nlohmann/json.hpp"
#if NLOHMANN_JSON_VERSION_MAJOR != 3 || NLOHMANN_JSON_VERSION_MINOR != 11 || NLOHMANN_JSON_VERSION_PATCH != 2
#error "The configured OpenAI SDK requires its bundled nlohmann/json 3.11.2"
#endif
#endif
#elif defined(CPPREQUEST_ENABLE_NLOHMANN_JSON) || __has_include(<nlohmann/json.hpp>)
#include <nlohmann/json.hpp>
#else
#include "nlohmann/json.hpp"
#endif

namespace openai {

namespace _detail {

// Json alias
using Json = nlohmann::json;

struct Response {
    std::string text;
    bool is_error{false};
    std::string error_message;
    long http_code{0}; // raw HTTP status code (0 if unknown/curl error)
    int retry_after_seconds{-1};
    std::map<std::string, std::string> headers;
    CURLcode transport_code{CURLE_OK};
    TransportErrorCategory transport_category{TransportErrorCategory::None};
    bool partial{false};
    bool cancelled{false};
    std::vector<std::pair<std::string, std::string>> raw_headers;
};

class HttpError : public std::runtime_error {
  public:
    explicit HttpError(Response response)
        : std::runtime_error(response.error_message),
          status(response.http_code), retry_after_seconds(response.retry_after_seconds),
          headers(std::move(response.headers)), body(std::move(response.text)),
          raw_headers(std::move(response.raw_headers)) {}

    long status;
    int retry_after_seconds;
    std::map<std::string, std::string> headers;
    std::string body;
    std::vector<std::pair<std::string, std::string>> raw_headers;
};

enum class StreamControl { Continue, Pause, Stop };

// Carries all error context from a failed stream so callers can classify
// whether the error is retryable (transport/rate-limit) or permanent
// (auth/quota/invalid-request).
struct StreamError {
    std::string message;  // human-readable or formatted error string
    std::string raw_body; // raw HTTP response body (for JSON classification)
    long http_code{0};    // 0 = transport error (no HTTP status)
    int retry_after_seconds{-1}; // from Retry-After header, -1 if absent
    std::map<std::string, std::string> headers{};
    CURLcode transport_code{CURLE_OK};
    TransportErrorCategory transport_category{TransportErrorCategory::None};
    bool partial{false};
    bool cancelled{false};
    std::vector<std::pair<std::string, std::string>> raw_headers{};
};

struct ChatStreamCallbacks {
    std::function<StreamControl(const Json &)> on_data;
    std::function<void()> on_done;
    std::function<void(const StreamError &)> on_error;
    // Optional synchronous control hook called during transfer progress.
    std::function<StreamControl()> control;
    std::stop_token stop_token{};
};

// Adapts SDK request settings to cpprequests.
class Session {
  public:
    void setToken(const std::string &token, const std::string &organization) {
        std::lock_guard lock(settings_mutex_);
        settings_.token = token;
        settings_.organization = organization;
    }
    void setProxyUrl(const std::string &url) {
        std::lock_guard lock(settings_mutex_);
        settings_.proxy_url = url;
    }

    void setBeta(const std::string &beta) {
        std::lock_guard lock(settings_mutex_);
        settings_.beta = beta;
    }
    bool hasToken() const {
        std::lock_guard lock(settings_mutex_);
        return !settings_.token.empty();
    }
    void setTlsOptions(bool verify_peer, bool verify_host,
                       const std::string &ca_info, const std::string &ca_path);
    void setTimeouts(std::chrono::milliseconds connect_timeout,
                     std::chrono::milliseconds total_timeout);

    void setMultiformPart(
        const std::pair<std::string, std::string> &filefield_and_filepath,
        const std::map<std::string, std::string> &fields);

    Response get(const std::string &url) { return request(HttpMethod::GET, url); }
    Response post(const std::string &url, const std::string &body,
                  const std::string &contentType);
    template <class... Parts>
    Response postMultipart(const std::string &url,
                           const CurlRequestArgs::Multipart<Parts...> &body) {
        return request(HttpMethod::POST, url, body);
    }
    Response del(const std::string &url) {
        return request(HttpMethod::DELETE_, url);
    }
    Response streamRequest(const std::string &url, std::string body,
                           CurlRequestArgs::OnSse on_sse,
                           const ChatStreamCallbacks &callbacks);

  private:
    template <class... Args>
    Response request(std::string_view method, const std::string &url, Args &&...args);

    struct Settings {
        std::optional<std::string> proxy_url;
        std::string token;
        std::string organization;
        std::string beta;
        bool verify_peer{true};
        bool verify_host{true};
        std::string ca_info;
        std::string ca_path;
        std::chrono::milliseconds connect_timeout{5000};
        std::chrono::milliseconds total_timeout{30000};
    };

    mutable std::mutex settings_mutex_;
    Settings settings_;
    std::optional<CurlRequestArgs::Multipart<CurlRequestArgs::File,
                                             CurlRequestArgs::Fields>> multipart_;
    std::mutex mutex_request_;
    CurlHttpRequest client_;
};

inline void Session::setTimeouts(std::chrono::milliseconds connect_timeout,
                                 std::chrono::milliseconds total_timeout) {
    std::lock_guard lock(settings_mutex_);
    settings_.connect_timeout = std::max(connect_timeout, std::chrono::milliseconds{0});
    settings_.total_timeout = std::max(total_timeout, std::chrono::milliseconds{0});
}

inline void Session::setTlsOptions(bool verify_peer, bool verify_host,
                                   const std::string &ca_info,
                                   const std::string &ca_path) {
    std::lock_guard lock(settings_mutex_);
    settings_.verify_peer = verify_peer;
    settings_.verify_host = verify_host;
    settings_.ca_info = ca_info;
    settings_.ca_path = ca_path;
}

inline auto fileMultipart(
    const std::pair<std::string, std::string> &file,
    const std::map<std::string, std::string> &fields) {
    using namespace CurlRequestArgs;
    std::vector<Field> parts;
    parts.reserve(fields.size());
    for (const auto &[name, value] : fields) {
        parts.push_back(Field{name, value});
    }
    return Multipart{File{file.first, file.second}, Fields{std::move(parts)}};
}

inline void Session::setMultiformPart(
    const std::pair<std::string, std::string> &file,
    const std::map<std::string, std::string> &fields) {
    auto body = fileMultipart(file, fields);
    std::lock_guard lock(settings_mutex_);
    multipart_ = std::move(body);
}

inline std::string providerErrorMessage(const Json &error) {
    if (error.contains("message") && error.at("message").is_string()) {
        return error.at("message").get<std::string>();
    }
    return error.dump();
}

inline std::string httpErrorMessage(const HttpResponse &response) {
    std::string message = "HTTP " + std::to_string(response.status);
    if (response.text.empty()) {
        return message;
    }
    const auto json = Json::parse(response.text, nullptr, false);
    if (json.contains("error")) {
        return message + ": " + providerErrorMessage(json.at("error"));
    }
    constexpr std::size_t maxSnippet = 512;
    return message + ": " + response.text.substr(0, maxSnippet) +
           (response.text.size() > maxSnippet ? "..." : "");
}

inline int retryAfterSeconds(const HttpResponse &response) {
    const auto retry = response.retryAfter();
    return retry ? static_cast<int>(std::min<std::chrono::seconds::rep>(
                       retry->count(), std::numeric_limits<int>::max()))
                 : -1;
}

template <class... Args>
inline Response Session::request(std::string_view method, const std::string &url,
                                 Args &&...args) {
    using namespace CurlRequestArgs;
    std::lock_guard<std::mutex> lock(mutex_request_);
    const auto settings = [this] {
        std::lock_guard settings_lock(settings_mutex_);
        return settings_;
    }();
    Headers headers;
    if (!settings.organization.empty()) {
        headers.headers.emplace("OpenAI-Organization", settings.organization);
    }
    if (!settings.beta.empty()) {
        headers.headers.emplace("OpenAI-Beta", settings.beta);
    }
    // cpprequests combines peer and host verification. Preserve the independent
    // flags and CA directory through the native option hook.
    const auto tls = WithCurl{[&settings](CURL *handle) {
        CurlDetail::checkCurl(curl_easy_setopt(handle, CURLOPT_SSL_VERIFYPEER,
                                               settings.verify_peer ? 1L : 0L),
                              "CURLOPT_SSL_VERIFYPEER");
        if (!settings.ca_path.empty()) {
            CurlDetail::checkCurl(
                curl_easy_setopt(handle, CURLOPT_CAPATH, settings.ca_path.c_str()),
                "CURLOPT_CAPATH");
        }
    }};
    HttpResponse response;
    CURLcode code = CURLE_OK;
    TransportErrorCategory category = TransportErrorCategory::None;
    std::string message;
    try {
        if (settings.proxy_url) {
            client_.setProxy(*settings.proxy_url);
        }
        if (settings.ca_info.empty()) {
            client_.setCaInfo(std::nullopt);
        } else {
            client_.setCaInfo(std::filesystem::path{settings.ca_info});
        }
        response = client_.request(
            method, url, BearerAuth{settings.token}, headers,
            Timeout{settings.total_timeout}, ConnectTimeout{settings.connect_timeout},
            VerifySsl{settings.verify_host}, tls, std::forward<Args>(args)...);
    } catch (const CurlError &error) {
        code = error.code();
        category = error.category();
        response.status = error.httpStatus();
        response.text = error.errorBody();
        response.headers = error.headers();
        response.partial = error.partialTransfer();
        message = error.what();
    }
    if (response.isError()) {
        if (!message.empty()) {
            message += "; ";
        }
        message += httpErrorMessage(response);
    }
    return {std::move(response.text), !message.empty(), std::move(message),
            response.status, retryAfterSeconds(response), std::move(response.headers),
            code, category, response.partial,
            response.stoppedByCallback || category == TransportErrorCategory::Cancelled,
            std::move(response.rawHeaders)};
}

inline Response Session::post(const std::string &url, const std::string &body,
                              const std::string &contentType) {
    using namespace CurlRequestArgs;
    if (contentType == "multipart/form-data") {
        auto multipart = [this] {
            std::lock_guard lock(settings_mutex_);
            return std::exchange(multipart_, std::nullopt);
        }();
        if (!multipart) {
            throw std::invalid_argument("Multipart POST requires setMultiformPart");
        }
        return request(HttpMethod::POST, url, *multipart);
    }
    if (contentType == "application/json") {
        return request(HttpMethod::POST, url, CurlRequestArgs::Json{body});
    }
    return request(HttpMethod::POST, url, RawData{body, contentType});
}

inline Response Session::streamRequest(const std::string &url, std::string body,
                                       CurlRequestArgs::OnSse on_sse,
                                       const ChatStreamCallbacks &callbacks) {
    using namespace CurlRequestArgs;
    if (!callbacks.control) {
        return request(HttpMethod::POST, url, CurlRequestArgs::Json{std::move(body)},
                       std::move(on_sse), StopToken{callbacks.stop_token});
    }

    struct Progress {
        const ChatStreamCallbacks &callbacks;
        std::exception_ptr failure;

        bool stopped() const {
            return callbacks.stop_token.stop_requested() ||
                   callbacks.control() == StreamControl::Stop;
        }

        static int check(void *context, curl_off_t, curl_off_t,
                         curl_off_t, curl_off_t) noexcept {
            auto &progress = *static_cast<Progress *>(context);
            try {
                return progress.stopped() ? 1 : 0;
            } catch (...) {
                progress.failure = std::current_exception();
                return 1;
            }
        }
    } progress{callbacks, {}};
    if (progress.stopped()) {
        return {{}, true, "Stream cancelled", 0, -1, {},
                CURLE_ABORTED_BY_CALLBACK, TransportErrorCategory::Cancelled,
                false, true, {}};
    }

    // Adapt the existing synchronous control predicate to libcurl progress
    // notifications, including idle intervals.
    const auto native_progress = WithCurl{[&](CURL *handle) {
        CurlDetail::checkCurl(curl_easy_setopt(handle, CURLOPT_XFERINFOFUNCTION,
                                               &Progress::check),
                              "CURLOPT_XFERINFOFUNCTION");
        CurlDetail::checkCurl(curl_easy_setopt(handle, CURLOPT_XFERINFODATA, &progress),
                              "CURLOPT_XFERINFODATA");
        CurlDetail::checkCurl(curl_easy_setopt(handle, CURLOPT_NOPROGRESS, 0L),
                              "CURLOPT_NOPROGRESS");
    }};
    auto response = request(HttpMethod::POST, url, CurlRequestArgs::Json{std::move(body)},
                            std::move(on_sse), native_progress);
    if (progress.failure) {
        std::rethrow_exception(progress.failure);
    }
    return response;
}

// forward declaration for category structures
class OpenAI;

// https://platform.openai.com/docs/api-reference/models
// List and describe the various models available in the API. You can refer to
// the Models documentation to understand what models are available and the
// differences between them.
struct CategoryModel {
    Json list();
    Json retrieve(const std::string &model);

    CategoryModel(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/assistants
// Build assistants that can call models and use tools to perform tasks.
struct CategoryAssistants {
    Json create(Json input);
    Json retrieve(const std::string &assistants);
    Json modify(const std::string &assistants, Json input);
    Json del(const std::string &assistants);
    Json list();
    Json createFile(const std::string &assistants, Json input);
    Json retrieveFile(const std::string &assistants, const std::string &files);
    Json delFile(const std::string &assistants, const std::string &files);
    Json listFile(const std::string &assistants);

    CategoryAssistants(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/threads
// Create threads that assistants can interact with.
struct CategoryThreads {
    Json create();
    Json retrieve(const std::string &threads);
    Json modify(const std::string &threads, Json input);
    Json del(const std::string &threads);
    Json list();

    // https://platform.openai.com/docs/api-reference/messages
    // Create messages within threads
    Json createMessage(const std::string &threads, Json input);
    Json retrieveMessage(const std::string &threads,
                         const std::string &messages);
    Json modifyMessage(const std::string &threads, const std::string &messages,
                       Json input);
    Json listMessage(const std::string &threads);
    Json retrieveMessageFile(const std::string &threads,
                             const std::string &messages,
                             const std::string &files);
    Json listMessageFile(const std::string &threads,
                         const std::string &messages);

    // https://platform.openai.com/docs/api-reference/runs
    // Represents an execution run on a thread.
    Json createRun(const std::string &threads, Json input);
    Json retrieveRun(const std::string &threads, const std::string &runs);
    Json modifyRun(const std::string &threads, const std::string &runs,
                   Json input);
    Json listRun(const std::string &threads);
    Json submitToolOutputsToRun(const std::string &threads,
                                const std::string &runs, Json input);
    Json cancelRun(const std::string &threads, const std::string &runs);
    Json createThreadAndRun(Json input);
    Json retrieveRunStep(const std::string &threads, const std::string &runs,
                         const std::string &steps);
    Json listRunStep(const std::string &threads, const std::string &runs);

    CategoryThreads(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/completions
// Given a prompt, the model will return one or more predicted completions, and
// can also return the probabilities of alternative tokens at each position.
struct CategoryCompletion {
    Json create(Json input);

    // Streaming alias to chat streaming for parity with legacy API.
    void stream(Json input, const ChatStreamCallbacks &cb);

    CategoryCompletion(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/chat
// Given a prompt, the model will return one or more predicted chat completions.
struct CategoryChat {
    Json create(Json input);

    using StreamCallbacks = ChatStreamCallbacks;

    void stream(Json input, const StreamCallbacks &cb);

    CategoryChat(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/audio
// Learn how to turn audio into text.
struct CategoryAudio {
    Json transcribe(Json input);
    Json translate(Json input);

    CategoryAudio(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/edits
// Given a prompt and an instruction, the model will return an edited version of
// the prompt.
struct CategoryEdit {
    Json create(Json input);

    CategoryEdit(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/images
// Given a prompt and/or an input image, the model will generate a new image.
struct CategoryImage {
    Json create(Json input);
    Json edit(Json input);
    Json variation(Json input);

    CategoryImage(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/embeddings
// Get a vector representation of a given input that can be easily consumed by
// machine learning models and algorithms.
struct CategoryEmbedding {
    Json create(Json input);
    CategoryEmbedding(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

struct FileRequest {
    std::string file;
    std::string purpose;
};

// https://platform.openai.com/docs/api-reference/files
// Files are used to upload documents that can be used with features like
// Fine-tuning.
struct CategoryFile {
    Json list();
    Json upload(Json input);
    Json del(const std::string &file); // TODO
    Json retrieve(const std::string &file_id);
    Json content(const std::string &file_id);

    CategoryFile(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/fine-tunes
// Manage fine-tuning jobs to tailor a model to your specific training data.
struct CategoryFineTune {
    Json create(Json input);
    Json list();
    Json retrieve(const std::string &fine_tune_id);
    Json content(const std::string &fine_tune_id);
    Json cancel(const std::string &fine_tune_id);
    Json events(const std::string &fine_tune_id);
    Json del(const std::string &model);

    CategoryFineTune(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// https://platform.openai.com/docs/api-reference/moderations
// Given a input text, outputs if the model classifies it as violating OpenAI's
// content policy.
struct CategoryModeration {
    Json create(Json input);

    CategoryModeration(OpenAI &openai) : openai_{openai} {}

  private:
    OpenAI &openai_;
};

// OpenAI
class OpenAI {
  public:
    OpenAI(const std::string &token = "", const std::string &organization = "",
           bool throw_exception = true, const std::string &api_base_url = "",
           const std::string &beta = "")
        : throw_exception_{throw_exception} {
        auto effective_token = token;
        if (token.empty()) {
            if (const char *env_p = std::getenv("OPENAI_API_KEY")) {
                effective_token = env_p;
            }
        }
        if (api_base_url.empty()) {
            if (const char *env_p = std::getenv("OPENAI_API_BASE")) {
                base_url = std::string{env_p} + "/";
            } else {
                base_url = "https://api.openai.com/v1/";
            }
        } else {
            base_url = api_base_url;
        }
        session_.setToken(effective_token, organization);
        session_.setBeta(beta);
    }

    OpenAI(const OpenAI &) = delete;
    OpenAI &operator=(const OpenAI &) = delete;
    OpenAI(OpenAI &&) = delete;
    OpenAI &operator=(OpenAI &&) = delete;

    auto &setToken(const std::string &token = "",
                   const std::string &organization = "") {
        session_.setToken(token, organization);
        return *this;
    }

    auto &setProxy(const std::string &url) {
        session_.setProxyUrl(url);
        return *this;
    }

    auto &setBeta(const std::string &beta) {
        session_.setBeta(beta);
        return *this;
    }

    // Configure TLS verification (defaults: verify_peer = true, verify_host =
    // true).
    auto &setTlsOptions(bool verify_peer = true, bool verify_host = true,
                        const std::string &ca_info = "",
                        const std::string &ca_path = "") {
        session_.setTlsOptions(verify_peer, verify_host, ca_info, ca_path);
        return *this;
    }

    // Convenience to disable TLS verification (use only for debugging).
    auto &setInsecure() {
        setTlsOptions(false, false);
        return *this;
    }

    // Configure request timeouts.
    auto &setTimeouts(std::chrono::milliseconds connect_timeout,
                      std::chrono::milliseconds total_timeout) {
        session_.setTimeouts(connect_timeout, total_timeout);
        return *this;
    }

    auto &setThrowException(bool throw_exception) {
        throw_exception_ = throw_exception;
        return *this;
    }

    auto &setMultiformPart(
        const std::pair<std::string, std::string> &filefield_and_filepath,
        const std::map<std::string, std::string> &fields) {
        session_.setMultiformPart(filefield_and_filepath, fields);
        return *this;
    }

    Json post(const std::string &suffix, const std::string &data,
              const std::string &contentType) {
        const auto url = requestUrl(suffix, data);
        return parseResponse(session_.post(url, data, contentType));
    }

    template <class... Parts>
    Json postMultipart(const std::string &suffix,
                       const CurlRequestArgs::Multipart<Parts...> &body) {
        return parseResponse(session_.postMultipart(requestUrl(suffix, ""), body));
    }

    Json get(const std::string &suffix, const std::string &data = "") {
        return parseResponse(session_.get(requestUrl(suffix, data)), true);
    }

    Json post(const std::string &suffix, const Json &json,
              const std::string &contentType = "application/json") {
        return post(suffix, json.dump(), contentType);
    }

    Json del(const std::string &suffix) {
        return parseResponse(session_.del(requestUrl(suffix, "")));
    }

    std::string easyEscape(const std::string &text) {
        return RequestDetail::urlEncode(text);
    }

    void debug() const { std::cout << (session_.hasToken() ? "[redacted]\n" : "\n"); }

    void setBaseUrl(const std::string &url) {
        std::lock_guard lock(base_url_mutex_);
        base_url = url;
    }

    std::string getBaseUrl() const {
        std::lock_guard lock(base_url_mutex_);
        return base_url;
    }

    // Streaming POST helper (SSE) used by high-level categories.
    void stream(const std::string &suffix, const Json &json,
                const ChatStreamCallbacks &cb);

  private:
    mutable std::mutex base_url_mutex_;
    std::string base_url;

    std::string requestUrl(const std::string &suffix,
                           [[maybe_unused]] const std::string &data) const {
        auto url = getBaseUrl() + suffix;
#if OPENAI_VERBOSE_OUTPUT
        std::cout << "<< request: " << url << "  " << data << '\n';
#endif
        return url;
    }

    Json parseResponse(Response response, bool keep_text = false) {
        if (response.is_error) {
            if (throw_exception_ && response.transport_code != CURLE_OK) {
                throw CurlError(response.transport_code, response.error_message,
                                static_cast<int>(response.http_code), response.headers,
                                response.text, response.partial);
            }
            if (throw_exception_ && response.http_code >= 400) {
                throw HttpError(std::move(response));
            }
            trigger_error(response.error_message);
        }
        auto json = Json::parse(response.text, nullptr, false);
        if (json.is_discarded()) {
#if OPENAI_VERBOSE_OUTPUT
            std::cerr << "Response is not a valid JSON\n";
            std::cout << "<< " << response.text << "\n";
#endif
            return keep_text ? Json{{"Result", response.text}} : Json{};
        }
        if (!response.is_error && json.contains("error")) {
            trigger_error(json.at("error").dump());
        }
        return json;
    }

    void trigger_error(const std::string &msg) {
        if (throw_exception_) {
            throw std::runtime_error(msg);
        } else {
            std::cerr << "[OpenAI] error. Reason: " << msg << '\n';
        }
    }

  public:
    CategoryModel model{*this};
    CategoryAssistants assistant{*this};
    CategoryThreads thread{*this};
    CategoryCompletion completion{*this};
    CategoryEdit edit{*this};
    CategoryImage image{*this};
    CategoryEmbedding embedding{*this};
    CategoryFile file{*this};
    CategoryFineTune fine_tune{*this};
    CategoryModeration moderation{*this};
    CategoryChat chat{*this};
    CategoryAudio audio{*this};
    // CategoryEngine          engine{*this}; // Not handled since deprecated
    // (use Model instead)

  private:
    Session session_;
    std::atomic<bool> throw_exception_;
};

inline std::string bool_to_string(const bool b) {
    std::ostringstream ss;
    ss << std::boolalpha << b;
    return ss.str();
}

inline void OpenAI::stream(const std::string &suffix, const Json &json,
                           const ChatStreamCallbacks &cb) {
    auto body = json.dump();
    const auto url = requestUrl(suffix, body);
    const bool responses = suffix.substr(0, suffix.find('?')) == "responses";
    const char *missing_terminal = responses
        ? "OpenAI stream ended before a terminal Responses event"
        : "OpenAI stream ended before [DONE]";

    bool saw_done = false;
    bool saw_event = false;
    std::optional<StreamError> protocol_error;
    const auto fail = [&](std::string message, const std::string &data) {
        protocol_error.emplace();
        protocol_error->message = std::move(message);
        protocol_error->raw_body = data;
        return ::StreamControl::Stop;
    };
    auto on_sse = CurlRequestArgs::OnSse{[&](const ::SseEvent &event) {
        if (cb.stop_token.stop_requested() ||
            (cb.control && cb.control() == StreamControl::Stop)) {
            return ::StreamControl::Stop;
        }
        if (event.data == "[DONE]") {
            if (responses) {
                return fail(missing_terminal, event.data);
            }
            saw_done = true;
            return ::StreamControl::Stop;
        }
        saw_event = true;
        auto chunk = Json::parse(event.data, nullptr, event.event != "error");
        const auto error = chunk.find("error");
        if (error != chunk.end() && !error->is_null()) {
            return fail(providerErrorMessage(*error), event.data);
        }
        auto type = event.event;
        if (responses) {
            const auto json_type = chunk.find("type");
            if (json_type != chunk.end() && json_type->is_string()) {
                type = json_type->get<std::string>();
            }
        }
        if (event.event == "error" || type == "error") {
            return fail(responses && chunk.is_object()
                            ? providerErrorMessage(chunk) : event.data,
                        event.data);
        }
        if (responses && (type == "response.failed" || type == "response.incomplete")) {
            std::string message = type;
            const auto response = chunk.find("response");
            if (response != chunk.end()) {
                const auto detail = response->find(type == "response.failed"
                                                       ? "error" : "incomplete_details");
                if (detail != response->end() && !detail->is_null()) {
                    const auto reason = detail->find("reason");
                    message += ": " + (type == "response.incomplete" &&
                                       reason != detail->end() && reason->is_string()
                                           ? reason->get<std::string>()
                                           : providerErrorMessage(*detail));
                }
            }
            return fail(std::move(message), event.data);
        }
        if (cb.on_data && cb.on_data(chunk) == StreamControl::Stop) {
            return ::StreamControl::Stop;
        }
        if (responses && type == "response.completed") {
            saw_done = true;
            return ::StreamControl::Stop;
        }
        // Pause has historically been transient for OpenAI callbacks.
        return ::StreamControl::Continue;
    }};

    Response response{};
    try {
        response = session_.streamRequest(url, std::move(body), std::move(on_sse), cb);
    } catch (const std::exception &error) {
        if (!cb.on_error) {
            throw;
        }
        StreamError failure;
        failure.message = error.what();
        cb.on_error(failure);
        return;
    }
    if (saw_done && !response.is_error) {
        if (cb.on_done) {
            cb.on_done();
        }
        return;
    }

    const bool has_protocol_error = protocol_error.has_value();
    StreamError failure = has_protocol_error ? std::move(*protocol_error)
                                            : StreamError{};
    if (!has_protocol_error) {
        failure.message = response.cancelled ? "Stream cancelled" :
            response.is_error ? response.error_message :
                                missing_terminal;
        failure.raw_body = std::move(response.text);
    }
    failure.http_code = response.http_code;
    failure.retry_after_seconds = response.retry_after_seconds;
    failure.headers = std::move(response.headers);
    failure.raw_headers = std::move(response.raw_headers);
    failure.transport_code = response.transport_code;
    failure.transport_category = response.transport_category;
    failure.partial = response.partial || saw_event;
    failure.cancelled = response.cancelled && !has_protocol_error;
    if (cb.on_error) {
        cb.on_error(failure);
    } else if (!failure.cancelled) {
        trigger_error(failure.message);
    }
}

inline OpenAI &start(const std::string &token = "",
                     const std::string &organization = "",
                     bool throw_exception = true,
                     const std::string &api_base_url = "") {
    static OpenAI instance{token, organization, throw_exception, api_base_url};
    return instance;
}

inline OpenAI &instance() { return start(); }

inline Json post(const std::string &suffix, const Json &json) {
    return instance().post(suffix, json);
}

inline Json get(const std::string &suffix /*, const Json& json*/) {
    return instance().get(suffix);
}

// Helper functions to get category structures instance()

inline CategoryModel &model() { return instance().model; }

inline CategoryAssistants &assistant() { return instance().assistant; }

inline CategoryThreads &thread() { return instance().thread; }

inline CategoryCompletion &completion() { return instance().completion; }

inline CategoryChat &chat() { return instance().chat; }

inline CategoryAudio &audio() { return instance().audio; }

inline CategoryEdit &edit() { return instance().edit; }

inline CategoryImage &image() { return instance().image; }

inline CategoryEmbedding &embedding() { return instance().embedding; }

inline CategoryFile &file() { return instance().file; }

inline CategoryFineTune &fineTune() { return instance().fine_tune; }

inline CategoryModeration &moderation() { return instance().moderation; }

// Definitions of category methods

// GET https://api.openai.com/v1/models
// Lists the currently available models, and provides basic information about
// each one such as the owner and availability.
inline Json CategoryModel::list() { return openai_.get("models"); }

// GET https://api.openai.com/v1/models/{model}
// Retrieves a model instance, providing basic information about the model such
// as the owner and permissioning.
inline Json CategoryModel::retrieve(const std::string &model) {
    return openai_.get("models/" + model);
}

// POST https://api.openai.com/v1/assistants
// Create an assistant with a model and instructions.
inline Json CategoryAssistants::create(Json input) {
    return openai_.post("assistants", input);
}

// GET https://api.openai.com/v1/assistants/{assistant_id}
// Retrieves an assistant.
inline Json CategoryAssistants::retrieve(const std::string &assistants) {
    return openai_.get("assistants/" + assistants);
}

// POST https://api.openai.com/v1/assistants/{assistant_id}
// Modifies an assistant.
inline Json CategoryAssistants::modify(const std::string &assistants,
                                       Json input) {
    return openai_.post("assistants/" + assistants, input);
}

// DELETE https://api.openai.com/v1/assistants/{assistant_id}
// Delete an assistant.
inline Json CategoryAssistants::del(const std::string &assistants) {
    return openai_.del("assistants/" + assistants);
}

// GET https://api.openai.com/v1/assistants
// Returns a list of assistants.
inline Json CategoryAssistants::list() { return openai_.get("assistants"); }

// POST https://api.openai.com/v1/assistants/{assistant_id}/files
// Create an assistant file by attaching a File to an assistant.
inline Json CategoryAssistants::createFile(const std::string &assistants,
                                           Json input) {
    return openai_.post("assistants/" + assistants + "/files", input);
}

// GET https://api.openai.com/v1/assistants/{assistant_id}/files/{file_id}
// Retrieves an AssistantFile.
inline Json CategoryAssistants::retrieveFile(const std::string &assistants,
                                             const std::string &files) {
    return openai_.get("assistants/" + assistants + "/files/" + files);
}

// DELETE https://api.openai.com/v1/assistants/{assistant_id}/files/{file_id}
// Delete an assistant file.
inline Json CategoryAssistants::delFile(const std::string &assistants,
                                        const std::string &files) {
    return openai_.del("assistants/" + assistants + "/files/" + files);
}

// GET https://api.openai.com/v1/assistants/{assistant_id}/files
// Returns a list of assistant files.
inline Json CategoryAssistants::listFile(const std::string &assistants) {
    return openai_.get("assistants/" + assistants + "/files");
}

// POST https://api.openai.com/v1/threads
// Create a thread.
inline Json CategoryThreads::create() {
    Json input;
    return openai_.post("threads", input);
}

// GET https://api.openai.com/v1/threads/{thread_id}
// Retrieves a thread.
inline Json CategoryThreads::retrieve(const std::string &threads) {
    return openai_.get("threads/" + threads);
}

// POST https://api.openai.com/v1/threads/{thread_id}
// Modifies a thread.
inline Json CategoryThreads::modify(const std::string &threads, Json input) {
    return openai_.post("threads/" + threads, input);
}

// DELETE https://api.openai.com/v1/threads/{thread_id}
// Delete a thread.
inline Json CategoryThreads::del(const std::string &threads) {
    return openai_.del("threads/" + threads);
}

// POST https://api.openai.com/v1/threads/{thread_id}/messages
// Create a message.
inline Json CategoryThreads::createMessage(const std::string &threads,
                                           Json input) {
    return openai_.post("threads/" + threads + "/messages", input);
}

// GET https://api.openai.com/v1/threads/{thread_id}/messages/{message_id}
// Retrieve a message.
inline Json CategoryThreads::retrieveMessage(const std::string &threads,
                                             const std::string &messages) {
    return openai_.get("threads/" + threads + "/messages/" + messages);
}

// POST https://api.openai.com/v1/threads/{thread_id}/messages/{message_id}
// Modifies a message.
inline Json CategoryThreads::modifyMessage(const std::string &threads,
                                           const std::string &messages,
                                           Json input) {
    return openai_.post("threads/" + threads + "/messages/" + messages, input);
}

// GET https://api.openai.com/v1/threads/{thread_id}/messages
// Returns a list of messages for a given thread.
inline Json CategoryThreads::listMessage(const std::string &threads) {
    return openai_.get("threads/" + threads + "/messages");
}

// GET
// https://api.openai.com/v1/threads/{thread_id}/messages/{message_id}/files/{file_id}
// Retrieves a message file.
inline Json CategoryThreads::retrieveMessageFile(const std::string &threads,
                                                 const std::string &messages,
                                                 const std::string &files) {
    return openai_.get("threads/" + threads + "/messages/" + messages +
                       "/files/" + files);
}

// GET https://api.openai.com/v1/threads/{thread_id}/messages/{message_id}/files
// Returns a list of message files.
inline Json CategoryThreads::listMessageFile(const std::string &threads,
                                             const std::string &messages) {
    return openai_.get("threads/" + threads + "/messages/" + messages +
                       "/files");
}

// POST https://api.openai.com/v1/threads/{thread_id}/runs
// Create a run.
inline Json CategoryThreads::createRun(const std::string &threads, Json input) {
    return openai_.post("threads/" + threads + "/runs", input);
}

// GET https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}
// Retrieves a run.
inline Json CategoryThreads::retrieveRun(const std::string &threads,
                                         const std::string &runs) {
    return openai_.get("threads/" + threads + "/runs/" + runs);
}

// POST https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}
// Modifies a run.
inline Json CategoryThreads::modifyRun(const std::string &threads,
                                       const std::string &runs, Json input) {
    return openai_.post("threads/" + threads + "/runs/" + runs, input);
}

// GET https://api.openai.com/v1/threads/{thread_id}/runs
// Returns a list of runs belonging to a thread.
inline Json CategoryThreads::listRun(const std::string &threads) {
    return openai_.get("threads/" + threads + "/runs");
}

// POST
// https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}/submit_tool_outputs
// When a run has the status: "requires_action" and required_action.type is
// submit_tool_outputs, this endpoint can be used to submit the outputs from the
// tool calls once they're all completed. All outputs must be submitted in a
// single request.
inline Json CategoryThreads::submitToolOutputsToRun(const std::string &threads,
                                                    const std::string &runs,
                                                    Json input) {
    return openai_.post(
        "threads/" + threads + "/runs/" + runs + "submit_tool_outputs", input);
}

// POST https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}/cancel
// Cancels a run that is in_progress.
inline Json CategoryThreads::cancelRun(const std::string &threads,
                                       const std::string &runs) {
    Json input;
    return openai_.post("threads/" + threads + "/runs/" + runs + "/cancel",
                        input);
}

// POST https://api.openai.com/v1/threads/runs
// Create a thread and run it in one request.
inline Json CategoryThreads::createThreadAndRun(Json input) {
    return openai_.post("threads/runs", input);
}

// GET
// https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}/steps/{step_id}
// Retrieves a run step.
inline Json CategoryThreads::retrieveRunStep(const std::string &threads,
                                             const std::string &runs,
                                             const std::string &steps) {
    return openai_.get("threads/" + threads + "/runs/" + runs + "/steps/" +
                       steps);
}

// GET https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}/steps
// Returns a list of run steps belonging to a run.
inline Json CategoryThreads::listRunStep(const std::string &threads,
                                         const std::string &runs) {
    return openai_.get("threads/" + threads + "/runs/" + runs + "/steps");
}

// POST https://api.openai.com/v1/completions
// Creates a completion for the provided prompt and parameters
inline Json CategoryCompletion::create(Json input) {
    return openai_.post("completions", input);
}

inline void CategoryCompletion::stream(Json input,
                                       const ChatStreamCallbacks &cb) {
    if (!input.contains("stream")) {
        input["stream"] = true;
    }
    openai_.stream("completions", std::move(input), cb);
}

// POST https://api.openai.com/v1/chat/completions
// Creates a chat completion for the provided prompt and parameters
inline Json CategoryChat::create(Json input) {
    return openai_.post("chat/completions", input);
}

inline void CategoryChat::stream(Json input, const StreamCallbacks &cb) {
    if (!input.contains("stream")) {
        input["stream"] = true;
    }
    openai_.stream("chat/completions", input, cb);
}

// POST https://api.openai.com/v1/audio/transcriptions
// Transcribes audio into the input language.
inline Json CategoryAudio::transcribe(Json input) {
    auto lambda = [input]() -> std::map<std::string, std::string> {
        std::map<std::string, std::string> temp;
        temp.insert({"model", input["model"].get<std::string>()});
        if (input.contains("language")) {
            temp.insert({"language", input["language"].get<std::string>()});
        }
        if (input.contains("prompt")) {
            temp.insert({"prompt", input["prompt"].get<std::string>()});
        }
        if (input.contains("response_format")) {
            temp.insert({"response_format",
                         input["response_format"].get<std::string>()});
        }
        if (input.contains("temperature")) {
            temp.insert({"temperature",
                         std::to_string(input["temperature"].get<float>())});
        }
        return temp;
    };
    return openai_.postMultipart(
        "audio/transcriptions",
        fileMultipart({"file", input["file"].get<std::string>()}, lambda()));
}

// POST https://api.openai.com/v1/audio/translations
// Translates audio into into English..
inline Json CategoryAudio::translate(Json input) {
    auto lambda = [input]() -> std::map<std::string, std::string> {
        std::map<std::string, std::string> temp;
        temp.insert({"model", input["model"].get<std::string>()});
        if (input.contains("language")) {
            temp.insert({"language", input["language"].get<std::string>()});
        }
        if (input.contains("prompt")) {
            temp.insert({"prompt", input["prompt"].get<std::string>()});
        }
        if (input.contains("response_format")) {
            temp.insert({"response_format",
                         input["response_format"].get<std::string>()});
        }
        if (input.contains("temperature")) {
            temp.insert({"temperature",
                         std::to_string(input["temperature"].get<float>())});
        }
        return temp;
    };
    return openai_.postMultipart(
        "audio/translations",
        fileMultipart({"file", input["file"].get<std::string>()}, lambda()));
}

// POST https://api.openai.com/v1/translations
// Creates a new edit for the provided input, instruction, and parameters
inline Json CategoryEdit::create(Json input) {
    return openai_.post("edits", input);
}

// POST https://api.openai.com/v1/images/generations
// Given a prompt and/or an input image, the model will generate a new image.
inline Json CategoryImage::create(Json input) {
    return openai_.post("images/generations", input);
}

// POST https://api.openai.com/v1/images/edits
// Creates an edited or extended image given an original image and a prompt.
inline Json CategoryImage::edit(Json input) {
    std::string prompt = input["prompt"].get<std::string>(); // required
    // Default values
    std::string mask = "";
    int n = 1;
    std::string size = "1024x1024";
    std::string response_format = "url";
    std::string user = "";

    if (input.contains("mask")) {
        mask = input["mask"].get<std::string>();
    }
    if (input.contains("n")) {
        n = input["n"].get<int>();
    }
    if (input.contains("size")) {
        size = input["size"].get<std::string>();
    }
    if (input.contains("response_format")) {
        response_format = input["response_format"].get<std::string>();
    }
    if (input.contains("user")) {
        user = input["user"].get<std::string>();
    }
    return openai_.postMultipart(
        "images/edits",
        fileMultipart({"image", input["image"].get<std::string>()},
                      {{"prompt", prompt},
                       {"mask", mask},
                       {"n", std::to_string(n)},
                       {"size", size},
                       {"response_format", response_format},
                       {"user", user}}));
}

// POST https://api.openai.com/v1/images/variations
// Creates a variation of a given image.
inline Json CategoryImage::variation(Json input) {
    // Default values
    int n = 1;
    std::string size = "1024x1024";
    std::string response_format = "url";
    std::string user = "";

    if (input.contains("n")) {
        n = input["n"].get<int>();
    }
    if (input.contains("size")) {
        size = input["size"].get<std::string>();
    }
    if (input.contains("response_format")) {
        response_format = input["response_format"].get<std::string>();
    }
    if (input.contains("user")) {
        user = input["user"].get<std::string>();
    }
    return openai_.postMultipart(
        "images/variations",
        fileMultipart({"image", input["image"].get<std::string>()},
                      {{"n", std::to_string(n)},
                       {"size", size},
                       {"response_format", response_format},
                       {"user", user}}));
}

inline Json CategoryEmbedding::create(Json input) {
    return openai_.post("embeddings", input);
}

inline Json CategoryFile::list() { return openai_.get("files"); }

inline Json CategoryFile::upload(Json input) {
    return openai_.postMultipart(
        "files", fileMultipart({"file", input["file"].get<std::string>()},
                               {{"purpose", input["purpose"].get<std::string>()}}));
}

inline Json CategoryFile::del(const std::string &file_id) {
    return openai_.del("files/" + file_id);
}

inline Json CategoryFile::retrieve(const std::string &file_id) {
    return openai_.get("files/" + file_id);
}

inline Json CategoryFile::content(const std::string &file_id) {
    return openai_.get("files/" + file_id + "/content");
}

inline Json CategoryFineTune::create(Json input) {
    return openai_.post("fine-tunes", input);
}

inline Json CategoryFineTune::list() { return openai_.get("fine-tunes"); }

inline Json CategoryFineTune::retrieve(const std::string &fine_tune_id) {
    return openai_.get("fine-tunes/" + fine_tune_id);
}

inline Json CategoryFineTune::content(const std::string &fine_tune_id) {
    return openai_.get("fine-tunes/" + fine_tune_id + "/content");
}

inline Json CategoryFineTune::cancel(const std::string &fine_tune_id) {
    return openai_.post("fine-tunes/" + fine_tune_id + "/cancel", Json{});
}

inline Json CategoryFineTune::events(const std::string &fine_tune_id) {
    return openai_.get("fine-tunes/" + fine_tune_id + "/events");
}

inline Json CategoryFineTune::del(const std::string &model) {
    return openai_.del("models/" + model);
}

inline Json CategoryModeration::create(Json input) {
    return openai_.post("moderations", input);
}

} // namespace _detail

// Public interface

using _detail::OpenAI;
using _detail::HttpError;

// instance
using _detail::instance;
using _detail::start;

// Generic methods
using _detail::get;
using _detail::post;

// Helper categories access
using _detail::assistant;
using _detail::audio;
using _detail::CategoryChat;
using _detail::CategoryCompletion;
using _detail::chat;
using _detail::ChatStreamCallbacks;
using _detail::completion;
using _detail::edit;
using _detail::embedding;
using _detail::file;
using _detail::fineTune;
using _detail::image;
using _detail::model;
using _detail::moderation;
using _detail::StreamControl;
using _detail::StreamError;
using _detail::thread;

using _detail::Json;

} // namespace openai

#endif // OPENAI_HPP_
