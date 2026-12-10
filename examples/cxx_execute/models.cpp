#!/usr/bin/env -S cxx_execute

import std;
import dotenv;
import openai;

int main() {
    openai::start();
    auto models = openai::model().list();
    std::println("{}", models.dump(2));
}
