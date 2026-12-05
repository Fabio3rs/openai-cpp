set(TARGETS_EXAMPLES
    00-showcase
    01-model
    02-completion
    03-edit
    04-image
    05-embedding
    06-file
    07-fine-tune
    09-instances
    10-chat
    11-audio
    12-moderation
    13-chat-stream
)

foreach(name IN LISTS TARGETS_EXAMPLES)
    add_executable(${name} ${name}.cpp)
    target_compile_options(${name} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -pedantic>
    )
    target_link_libraries(${name} PRIVATE openai::openai-cpp)
endforeach()
