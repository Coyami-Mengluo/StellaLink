#pragma once
#include "gguf.h"
#include <array>
#include <algorithm>
#include <string_view>

namespace stella {
// The front end passes the UTF-8 byte offsets of its Unicode regex segments.
// Negative entries denote template controls only, never literal user content.
class Tokenizer {
    struct Merge { int rank, result; };
    std::vector<std::string> pieces;
    std::unordered_map<uint64_t,Merge> ranks;
    std::array<int,256> initial;
    std::vector<int> controls;
    std::unordered_map<std::string,int> toolText;
    std::vector<int> stops;
    Floats spmScores;
    std::vector<std::string> spellings;
    std::unordered_map<std::string_view,int> symbols;
    bool prefixSpace=false;
    bool rankBpe=false;
    std::unordered_map<std::string_view,int> byteRanks;
    size_t maxRankBytes=0;
    void prepareRankBpe(const VocabData &data);
    void rankPiece(Bytes text,std::vector<int> &out) const;
    void prepareSpm(VocabData data);
    void spmPiece(Bytes text,bool first,std::vector<int> &out) const;
    int eos;
    void piece(Bytes data, std::vector<int> &out) const;
public:
    explicit Tokenizer(VocabData data);
    Tokenizer(const Tokenizer &)=delete;
    Tokenizer &operator=(const Tokenizer &)=delete;
    std::vector<int> encode(Bytes text,std::span<const int> ends) const;
    const std::string &decode(int id) const { return pieces.at(id); }
    bool stop(int id) const {
        return std::find(stops.begin(),stops.end(),id)!=stops.end();
    }
};
}
