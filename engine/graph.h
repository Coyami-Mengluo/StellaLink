#pragma once
#include "vk_context.h"
#include <memory>
namespace stella::vk {
// Reusable matrix product with explicitly synchronized, host visible tensors.
class Graph {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    Graph();
    ~Graph();
    void open(int m,int k,int n,bool half,bool wide,bool stats,uint64_t maxBytes,bool integer=false,int batches=1);
    bool statsEnabled() const;
    void *mapped(int binding);
    void submit();
    size_t bytes() const;
    uint64_t statsBytes() const;
    size_t activeStatsBytes() const;
};
}
