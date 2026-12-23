#include "q4_layout.h"
#include "reader.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Header-only synthetic GGUFs: all payloads are advertised, never materialized.
// The test runs the same bounded Layout(Bytes,total) used by JNI preview.
namespace {
using namespace stella;
using Buffer = std::vector<byte>;
template <class T> void append(Buffer &b, T v) {
    auto at = b.size();
    b.resize(at + sizeof(T));
    std::memcpy(b.data() + at, &v, sizeof(T));
}
void str(Buffer &b, const std::string &s) {
    append(b, uint64_t(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}
constexpr uint64_t missing = std::numeric_limits<uint64_t>::max();
struct Shape {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = F32;
    uint64_t offset = missing;
};
struct Fixture {
    std::vector<std::pair<std::string, Buffer>> metadata;
    std::vector<Shape> tensors;
    void meta(std::string key, Buffer bytes) {
        auto it =
            std::find_if(metadata.begin(), metadata.end(), [&](auto &m) { return m.first == key; });
        if (it == metadata.end())
            metadata.emplace_back(std::move(key), std::move(bytes));
        else
            it->second = std::move(bytes);
    }
    void s(std::string key, std::string value) {
        Buffer b;
        append(b, uint32_t(8));
        str(b, value);
        meta(std::move(key), std::move(b));
    }
    void u(std::string key, uint32_t value) {
        Buffer b;
        append(b, uint32_t(4));
        append(b, value);
        meta(std::move(key), std::move(b));
    }
    void f(std::string key, float value) {
        Buffer b;
        append(b, uint32_t(6));
        append(b, value);
        meta(std::move(key), std::move(b));
    }
    void uarr(std::string key, std::initializer_list<uint64_t> values) {
        Buffer b;
        append(b, uint32_t(9));
        append(b, uint32_t(10));
        append(b, uint64_t(values.size()));
        for (auto v : values)
            append(b, v);
        meta(std::move(key), std::move(b));
    }
    void tokens() {
        Buffer b;
        append(b, uint32_t(9));
        append(b, uint32_t(8));
        append(b, uint64_t(256));
        for (int t = 0; t < 256; t++)
            str(b, "token" + std::to_string(t));
        meta("tokenizer.ggml.tokens", std::move(b));
    }
    void tensor(std::string name, std::initializer_list<uint64_t> dims, uint32_t type = F32) {
        tensors.push_back({std::move(name), std::vector<uint64_t>(dims), type});
    }
    Shape &get(const std::string &name) {
        for (auto &t : tensors)
            if (t.name == name)
                return t;
        throw std::runtime_error("Test fixture missing " + name);
    }
    void hc(std::string name, bool output, bool grouped) {
        if (grouped)
            tensor(name + "_norm.weight", {128, 2});
        else
            tensor(name + "_norm.weight", {256});
        tensor(name + "_up.weight", {32, 256});
        if (output)
            tensor(name + "_down.weight", {256, 32});
        else
            tensor(name + "_down_inject.weight", {256, 34});
    }
    std::pair<Buffer, uint64_t> build() const {
        Buffer b;
        append(b, uint32_t(0x46554747));
        append(b, uint32_t(3));
        append(b, uint64_t(tensors.size()));
        append(b, uint64_t(metadata.size()));
        for (auto &m : metadata) {
            str(b, m.first);
            b.insert(b.end(), m.second.begin(), m.second.end());
        }
        uint64_t next = 0;
        for (auto &t : tensors) {
            str(b, t.name);
            append(b, uint32_t(t.dims.size()));
            for (auto d : t.dims)
                append(b, d);
            append(b, t.type);
            append(b, t.offset == missing ? next : t.offset);
            // Produce normal aligned offsets with checked arithmetic. Deliberately
            // malformed huge dimensions remain in the header, not in a size
            // calculation.
            uint64_t bytes = t.type == F16 ? 2 : 4;
            bool valid = true;
            for (auto d : t.dims) {
                if (d == 0 || d > 0x7fffffff || bytes > (1ull << 36) / d) {
                    valid = false;
                    break;
                }
                bytes *= d;
            }
            if (valid)
                next = (next + bytes + 31) & ~uint64_t(31);
        }
        uint64_t start = (b.size() + 31) & ~uint64_t(31);
        return {std::move(b), start + next};
    }
};
Fixture make(bool ple = false, bool grouped = false, int pleConv = 4, bool ple3d = false,
             bool twoAttention = false) {
    Fixture a;
    std::string p = "qwen4exp.";
    a.s("general.architecture", "qwen4exp");
    a.s("general.name", "tiny-layout-fixture");
    a.s("tokenizer.ggml.model", "gpt2");
    a.s("tokenizer.ggml.pre", "qwen4");
    a.u("tokenizer.ggml.eos_token_id", 255);
    a.tokens();
    a.u("general.alignment", 32);
    a.u(p + "embedding_length", 128);
    a.u(p + "block_count", 4);
    a.u(p + "context_length", 64);
    a.u(p + "attention.head_count", 4);
    a.u(p + "attention.head_count_kv", 1);
    a.u(p + "attention.key_length", 32);
    a.u(p + "attention.value_length", 32);
    a.u(p + "rope.dimension_count", 32);
    a.f(p + "rope.freq_base", 10000.f);
    a.u(p + "hyper_connection.count", 2);
    a.u(p + "hyper_connection.low_rank", 32);
    a.u(p + "expert_count", 2);
    a.u(p + "expert_used_count", 1);
    a.u(p + "expert_feed_forward_length", 32);
    a.u(p + "expert_shared_feed_forward_length", 32);
    a.u(p + "ssm.state_size", 16);
    a.u(p + "ssm.conv_kernel", 4);
    a.u(p + "ssm.group_count", 1);
    a.u(p + "ssm.time_step_rank", 2);
    a.u(p + "ssm.inner_size", 32);
    a.f(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    a.u(p + "attention.indexer.key_length", 32);
    a.u(p + "attention.indexer.head_count", 2);
    a.u(p + "attention.indexer.top_k", 4);
    if (twoAttention) {
        a.uarr(p + "attention.recurrent_layers", {1, 1, 0, 0});
        a.uarr(p + "attention.compress_ratios", {0, 0, 2, 2});
    } else {
        a.uarr(p + "attention.recurrent_layers", {1, 1, 1, 0});
        a.uarr(p + "attention.compress_ratios", {0, 0, 0, 2});
    }
    a.tensor("token_embd.weight", {128, 256});
    a.tensor("output.weight", {128, 256});
    a.hc("output_hc", true, grouped);
    for (int i = 0; i < 4; i++) {
        const auto b = "blk." + std::to_string(i) + ".";
        a.hc(b + "hc_attn", false, grouped);
        a.hc(b + "hc_ffn", false, grouped);
        if (i < (twoAttention ? 2 : 3)) {
            a.tensor(b + "attn_qkv_gate.weight", {128, 96});
            a.tensor(b + "ssm_conv1d.weight", {4, 64});
            a.tensor(b + "ssm_a", {2});
            a.tensor(b + "ssm_dt.bias", {2});
            a.tensor(b + "ssm_beta_alpha.weight", {128, 4});
            a.tensor(b + "ssm_norm.weight", {16});
            a.tensor(b + "ssm_out.weight", {32, 128});
        } else {
            a.tensor(b + "attn_q.weight", {128, 256});
            a.tensor(b + "attn_k.weight", {128, 32});
            a.tensor(b + "attn_v.weight", {128, 32});
            a.tensor(b + "attn_output.weight", {128, 128});
            a.tensor(b + "attn_q_norm.weight", {32});
            a.tensor(b + "attn_k_norm.weight", {32});
            a.tensor(b + "indexer.q_proj.weight", {128, 64});
            a.tensor(b + "indexer.k_proj.weight", {128, 32});
            a.tensor(b + "indexer.q_norm.weight", {32});
            a.tensor(b + "indexer.k_norm.weight", {32});
        }
        a.tensor(b + "ffn_gate_inp.weight", {128, 2});
        a.tensor(b + "ffn_gate_exps.weight", {128, 32, 2});
        a.tensor(b + "ffn_up_exps.weight", {128, 32, 2});
        a.tensor(b + "ffn_down_exps.weight", {32, 128, 2});
        a.tensor(b + "ffn_gate_inp_shexp.weight", {128});
        a.tensor(b + "ffn_gate_shexp.weight", {128, 32});
        a.tensor(b + "ffn_up_shexp.weight", {128, 32});
        a.tensor(b + "ffn_down_shexp.weight", {32, 128});
    }
    if (ple) {
        a.uarr(p + "ple.layers", {1});
        a.u(p + "ple.ngram_size", 2);
        a.u(p + "ple.heads_per_ngram", 2);
        a.u(p + "embedding_length_per_layer_input", 64);
        a.u(p + "ple.conv_kernel", pleConv);
        a.u(p + "ple.eos_token_id", 255);
        a.uarr(p + "ple.layer_multipliers", {23703573157769ull, 20109073645365ull});
        a.uarr(p + "ple.head_offsets", {0, 8});
        a.uarr(p + "ple.head_vocab_sizes", {8, 8});
        a.tensor("per_layer_token_embd.weight", {64, 16});
        a.tensor("per_layer_token_embd.scale", {1});
        const std::string b = "blk.1.";
        a.tensor(b + "ple_key.weight", {128, 256});
        a.tensor(b + "ple_value.weight", {128, 128});
        for (auto key : {"ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"}) {
            if (grouped)
                a.tensor(b + key, {128, 2});
            else
                a.tensor(b + key, {256});
        }
        if (ple3d)
            a.tensor(b + "ple_conv1d.weight", {uint64_t(pleConv), 1, 256}, F16);
        else
            a.tensor(b + "ple_conv1d.weight", {uint64_t(pleConv), 256}, F16);
    }
    return a;
}
void require(bool v, const std::string &message) {
    if (!v)
        throw std::runtime_error(message);
}
void accept(const Fixture &a, int fullLayers = 1, int pleConv = 0) {
    auto [header, total] = a.build();
    q4::Layout w(Bytes(header), total);
    require(w.layers == 4 && w.dim == 128 && w.kvLayers == fullLayers, "Unexpected parsed layout");
    require(w.headHc.norm.cols == 256 && w.headHc.norm.rows == 1, "HC gamma not normalized");
    require(w.fields()[12] == q4::ArchCode && w.fields()[13] == 10 && w.fields()[14] == 6,
            "Wrong model protocol fields");
    const auto f = w.fields();
    require(f.size() == 25 && f[3] == f[21] + 2 * f[22] && f[23] == w.poolSize() &&
                f[24] >= 16 * 1024 * 1024,
            "Invalid hybrid memory contract");
    require(w.storageBytes(4096) == uint64_t(f[21]) * 4096 + uint64_t(f[22]) * (4096 / f[23]),
            "Hybrid storage capacity disagrees with inspect contract");
    if (pleConv) {
        auto &t = w.blocks[1].ple.conv;
        require(w.pleLayer == 1 && w.pleConv == pleConv && t.cols == pleConv && t.rows == 256 &&
                    t.planes == 1,
                "PLE shape not normalized");
        require(w.multipliers[0] == 23703573157769ull, "PLE multiplier lost integer precision");
    } else
        require(w.pleLayer == -1, "Unexpected PLE");
}
void reject(const Fixture &a, const std::string &why, uint64_t cut = 0, bool cutHeader = false) {
    auto [header, total] = a.build();
    if (cutHeader)
        header.resize(header.size() - 1);
    else if (cut)
        total -= cut;
    std::string reason;
    try {
        q4::Layout w(Bytes(header), total);
    } catch (const std::exception &e) {
        reason = e.what();
    }
    require(!reason.empty(), "Malformed fixture was accepted");
    if (!why.empty())
        require(reason.find(why) != std::string::npos,
                "Unexpected rejection: " + reason + " (wanted " + why + ")");
}
} // namespace
int main() {
    int pass = 0, fail = 0;
    auto run = [&](const char *name, const std::function<void()> &test) {
        try {
            test();
            ++pass;
            std::printf("PASS %s\n", name);
        } catch (const std::exception &e) {
            ++fail;
            std::printf("FAIL %s: %s\n", name, e.what());
        }
    };
    run("flat HC gamma, no PLE", [] { accept(make()); });
    run("grouped HC gamma", [] { accept(make(false, true)); });
    run("two full attention layers, uniform pools",
        [] { accept(make(false, false, 4, false, true), 2); });
    run("PLE flattened convolution", [] { accept(make(true, true), 1, 4); });
    run("PLE 3D convolution", [] { accept(make(true, true, 4, true), 1, 4); });
    run("PLE one tap", [] { accept(make(true, true, 1, true), 1, 1); });
    run("transposed SSM convolution", [] {
        auto a = make();
        a.get("blk.0.ssm_conv1d.weight").dims = {64, 4};
        reject(a, "tensor shape mismatch");
    });
    run("arbitrary reshaped gamma", [] {
        auto a = make();
        a.get("blk.0.hc_attn_norm.weight").dims = {64, 4};
        reject(a, "tensor shape mismatch");
    });
    run("half gamma", [] {
        auto a = make();
        a.get("output_hc_norm.weight").type = F16;
        reject(a, "normalization must be F32");
    });
    run("nondefault expert scale", [] {
        auto a = make();
        a.f("qwen4exp.expert_weights_scale", 1.5f);
        reject(a, "expert weight scaling");
    });
    run("inconsistent QSA pools", [] {
        auto a = make(false, false, 4, false, true);
        a.uarr("qwen4exp.attention.compress_ratios", {0, 0, 2, 4});
        reject(a, "pool sizes must match");
    });
    run("nondivisible QSA budget", [] {
        auto a = make();
        a.u("qwen4exp.attention.indexer.top_k", 3);
        reject(a, "Invalid Qwen4 QSA pool size");
    });
    run("overlapping weights", [] {
        auto a = make();
        a.get("output.weight").offset = 0;
        reject(a, "Overlapping or truncated");
    });
    run("physical dimension overflow", [] {
        auto a = make();
        a.get("output.weight").dims = {0x80000000ull, 256};
        reject(a, "dimension overflow");
    });
    run("tensor size overflow", [] {
        auto a = make();
        a.get("output.weight").dims = {0x7fffffffull, 0x7fffffffull, 0x7fffffffull};
        reject(a, "tensor size overflow");
    });
    run("unaligned offset", [] {
        auto a = make();
        a.get("output.weight").offset = 1;
        reject(a, "tensor offset");
    });
    run("out of file offset", [] {
        auto a = make();
        a.get("output.weight").offset = 1ull << 39;
        reject(a, "tensor offset");
    });
    run("truncated payload", [] { reject(make(), "Overlapping or truncated", 32); });
    run("truncated header", [] { reject(make(), "", 0, true); });
    run("overlapping PLE heads", [] {
        auto a = make(true);
        a.uarr("qwen4exp.ple.head_offsets", {0, 7});
        reject(a, "Overlapping Qwen4 PLE heads");
    });
    run("PLE row overflow", [] {
        auto a = make(true);
        a.uarr("qwen4exp.ple.head_offsets", {0, 0x7fffffffull});
        reject(a, "PLE range overflow");
    });
    run("PLE row out of table", [] {
        auto a = make(true);
        a.uarr("qwen4exp.ple.head_offsets", {0, 9});
        reject(a, "PLE row range exceeds table");
    });
    run("transposed PLE convolution", [] {
        auto a = make(true);
        a.get("blk.1.ple_conv1d.weight").dims = {256, 4};
        reject(a, "tensor shape mismatch");
    });
    std::printf("Qwen4 layout: %d/%d PASS\n", pass, pass + fail);
    return fail ? 1 : 0;
}
