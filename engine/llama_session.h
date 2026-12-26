#pragma once
#include "engine.h"
#include <array>

namespace stella::compat {
// Code 13 is reserved for files that passed the llama.cpp text-model
// preflight but cannot be opened by the original profiles.
constexpr int Architecture=13;
struct Metadata {
    std::string name,arch;
    size_t size=0,kv=0,largest=0;
    int context=0,layers=0,dim=0,experts=0,used=0,vocab=0,quant=0;
    bool thinking=false;
    std::array<int64_t,21> fields() const;
};
Metadata inspect(int fd);
std::unique_ptr<Session> open(int fd,const Options &opt,int chat,int device);
} // namespace stella::compat
