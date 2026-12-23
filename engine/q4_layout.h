#pragma once
#include "gguf.h"
#include <array>
namespace stella::q4 {
constexpr int ArchCode = 12;
struct Hc {
    Tensor norm, down, up, inject;
};
struct Indexer {
    Tensor q, k, qNorm, kNorm;
    int pool = 0;
};
struct Ple {
    Tensor key, value, keyNorm, queryNorm, convNorm, conv;
};
struct Block {
    Layer core;
    Hc att, ffn;
    Indexer index;
    Ple ple;
};
struct Layout {
    Mapped file;
    VocabData vocab;
    std::string name;
    int dim = 0, layers = 0, totalLayers = 0, context = 0, heads = 0, kvHeads = 0, head = 0,
        rot = 0;
    int experts = 0, used = 0, hidden = 0, sharedHidden = 0, hc = 0, rank = 0;
    int stateDim = 0, convWidth = 0, keyGroups = 0, valueGroups = 0;
    int idxDim = 0, idxHeads = 0, idxTop = 0, kvLayers = 0, vocabSize = 0;
    int pleLayer = -1, pleNgram = 0, pleHeads = 0, plePerGram = 0, pleDim = 0, pleConv = 0,
        pleEos = -1;
    std::vector<uint64_t> multipliers, offsets, sizes;
    float epsilon = 0, theta = 0, pleScale = 1, attentionScale = 0;
    uint64_t always = 0, maxExpert = 0, stateBytes = 0, typeMask = 0;
    uint32_t dominant = 0;
    Tensor embed, output, pleTable;
    Hc headHc;
    std::vector<Block> blocks;
    explicit Layout(int fd, bool readVocab = true) : file(fd) { parse(readVocab); }
    Layout(Bytes prefix, uint64_t size) : file(prefix, size) { parse(false); }
    void parse(bool readVocab);
    int inner() const { return stateDim * valueGroups; }
    int channels() const { return stateDim * keyGroups * 2 + inner(); }
    int kvDim() const { return head * kvHeads; }
    int qDim() const { return head * heads; }
    uint64_t perToken() const { return uint64_t(kvLayers) * (4 * kvDim() + 4 * idxDim); }
    int poolSize() const;
    uint64_t kvPerToken() const { return uint64_t(kvLayers) * 4 * kvDim(); }
    uint64_t indexPerPool() const { return uint64_t(kvLayers) * 2 * idxDim; }
    uint64_t storageBytes(int capacity) const {
        return kvPerToken() * capacity + indexPerPool() * (capacity / poolSize());
    }
    uint64_t workspaceBytes() const;
    uint64_t dynamicBytes(int capacity) const {
        // Prefix, encoded-input and latency vectors are context-proportional too;
        // include capacity growth rather than hiding them in fixed IO scratch.
        return uint64_t(32) * capacity + uint64_t(8) * (capacity / poolSize());
    }
    std::array<int64_t, 25> fields() const;
};
bool candidate(const Mapped &file);
} // namespace stella::q4
