module;

#include <openai/openai.hpp>

export module openai;

export namespace openai {
    using ::openai::_detail::OpenAI;
    using ::openai::_detail::HttpError;
    using ::openai::_detail::instance;
    using ::openai::_detail::start;
    using ::openai::_detail::get;
    using ::openai::_detail::post;
    using ::openai::_detail::assistant;
    using ::openai::_detail::audio;
    using ::openai::_detail::CategoryChat;
    using ::openai::_detail::CategoryCompletion;
    using ::openai::_detail::chat;
    using ::openai::_detail::ChatStreamCallbacks;
    using ::openai::_detail::completion;
    using ::openai::_detail::edit;
    using ::openai::_detail::embedding;
    using ::openai::_detail::file;
    using ::openai::_detail::fineTune;
    using ::openai::_detail::image;
    using ::openai::_detail::model;
    using ::openai::_detail::moderation;
    using ::openai::_detail::StreamControl;
    using ::openai::_detail::StreamError;
    using ::openai::_detail::thread;
    using ::openai::_detail::Json;
}
