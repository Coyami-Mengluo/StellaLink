#include "q4_layout.h"
#include "reader.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
namespace stella::q4 {
namespace {
constexpr size_t MiB = 1ull << 20;
uint64_t integer(Reader &r, uint32_t type) {
    switch (type) {
    case 0:
    case 7:
        return r.num<uint8_t>();
    case 1: {
        auto n = r.num<int8_t>();
        check(n >= 0, "Negative Qwen4 integer");
        return n;
    }
    case 2:
        return r.num<uint16_t>();
    case 3: {
        auto n = r.num<int16_t>();
        check(n >= 0, "Negative Qwen4 integer");
        return n;
    }
    case 4:
        return r.num<uint32_t>();
    case 5: {
        auto n = r.num<int32_t>();
        check(n >= 0, "Negative Qwen4 integer");
        return n;
    }
    case 10:
        return r.num<uint64_t>();
    case 11: {
        auto n = r.num<int64_t>();
        check(n >= 0, "Negative Qwen4 integer");
        return n;
    }
    default:
        throw std::runtime_error("Qwen4 integer array has non-integer type");
    }
}
} // namespace
bool candidate(const Mapped &file) {
    Reader r(file);
    if (r.num<uint32_t>() != 0x46554747)
        return false;
    auto v = r.num<uint32_t>();
    if (v != 2 && v != 3)
        return false;
    r.num<uint64_t>();
    auto n = r.num<uint64_t>();
    check(n <= 16384, "GGUF metadata count is too large");
    for (uint64_t i = 0; i < n; i++) {
        auto key = r.str(512);
        auto t = r.num<uint32_t>();
        if (key == "general.architecture")
            return t == 8 && r.str(64) == "qwen4exp";
        if (t == 8)
            r.str(16 * MiB);
        else if (t == 9) {
            auto k = r.num<uint32_t>();
            auto c = r.num<uint64_t>();
            check(c <= 1048576, "GGUF array too large");
            r.skipArray(k, c);
        } else
            r.scalar(t);
    }
    return false;
}
void Layout::parse(bool readVocab) {
    Reader r(file);
    check(r.num<uint32_t>() == 0x46554747, "Not a GGUF file");
    auto v = r.num<uint32_t>();
    check(v == 2 || v == 3, "Unsupported GGUF version");
    auto nt = r.num<uint64_t>(), nk = r.num<uint64_t>();
    check(nt > 0 && nt <= 65536 && nk > 0 && nk <= 16384, "Invalid Qwen4 index count");
    std::unordered_map<std::string, double> nums;
    std::unordered_map<std::string, std::string> strings;
    std::unordered_map<std::string, std::vector<uint64_t>> arrays;
    std::unordered_set<std::string> seen;
    for (uint64_t i = 0; i < nk; i++) {
        auto key = r.str(512);
        check(seen.insert(key).second, "Duplicate GGUF metadata");
        auto type = r.num<uint32_t>();
        if (type == 8) {
            strings[key] = r.str(16 * MiB);
            continue;
        }
        if (type != 9) {
            nums[key] = r.scalar(type);
            continue;
        }
        auto kind = r.num<uint32_t>();
        auto n = r.num<uint64_t>();
        check(n <= 1048576, "Qwen4 metadata array too large");
        if (key == "tokenizer.ggml.tokens") {
            check(kind == 8 && n >= 256 && n <= 524288, "Invalid Qwen4 vocabulary");
            vocabSize = int(n);
            for (uint64_t j = 0; j < n; j++) {
                auto s = r.str(65536);
                if (readVocab)
                    vocab.tokens.push_back(std::move(s));
            }
        } else if (key == "tokenizer.ggml.token_type") {
            check(n <= 524288 && (kind == 4 || kind == 5), "Invalid Qwen4 token types");
            for (uint64_t j = 0; j < n; j++) {
                auto t = integer(r, kind);
                check(t <= 6, "Unknown Qwen4 token kind");
                if (readVocab)
                    vocab.kinds.push_back(int(t));
            }
        } else if (key.starts_with("qwen4exp.")) {
            check(n <= 4096, "Qwen4 architecture array too large");
            auto &a = arrays[key];
            a.reserve(n);
            for (uint64_t j = 0; j < n; j++)
                a.push_back(integer(r, kind));
        } else
            r.skipArray(kind, n);
    }
    check(strings["general.architecture"] == "qwen4exp", "Not a Qwen4 text model");
    auto get = [&](std::string key, int lo, int hi, int def = -1) {
        double d = nums.contains(key) ? nums.at(key) : def;
        check(std::isfinite(d) && d >= lo && d <= hi && d == std::floor(d),
              "Invalid Qwen4 metadata: " + key);
        return int(d);
    };
    const std::string p = "qwen4exp.";
    auto g = [&](const char *k, int lo, int hi, int def = -1) { return get(p + k, lo, hi, def); };
    auto number = [&](const char *k, float def) {
        return nums.contains(p + k) ? float(nums.at(p + k)) : def;
    };
    check(get("split.count", 0, 65536, 0) <= 1, "Import the complete merged Qwen4 file");
    check(strings["tokenizer.ggml.model"] == "gpt2" && strings["tokenizer.ggml.pre"] == "qwen4",
          "Unsupported Qwen4 tokenizer");
    check(vocabSize >= 256 &&
              (!readVocab || vocab.kinds.empty() || vocab.kinds.size() == size_t(vocabSize)),
          "Qwen4 vocabulary mismatch");
    vocab.chat = static_cast<Chat>(10);
    vocab.split = static_cast<Split>(6);
    vocab.eos = get("tokenizer.ggml.eos_token_id", 0, vocabSize - 1);
    vocab.bos = get("tokenizer.ggml.bos_token_id", -1, vocabSize - 1, -1);
    vocab.addBos = false;
    name = strings["general.name"].substr(0, 120);
    if (name.empty())
        name = "Qwen4";
    dim = g("embedding_length", 128, 16384);
    totalLayers = g("block_count", 1, 256);
    int mtp = g("nextn_predict_layers", 0, totalLayers - 1, 0);
    layers = totalLayers - mtp;
    context = g("context_length", 64, 16777216);
    heads = g("attention.head_count", 1, 256);
    kvHeads = g("attention.head_count_kv", 1, heads);
    head = g("attention.key_length", 16, 512);
    check(head == g("attention.value_length", 16, 512) && heads % kvHeads == 0,
          "Invalid Qwen4 KV heads");
    rot = g("rope.dimension_count", 2, head);
    check(rot % 2 == 0 && dim % 32 == 0, "Invalid Qwen4 RoPE dimensions");
    hc = g("hyper_connection.count", 2, 32);
    rank = g("hyper_connection.low_rank", 1, 16384);
    experts = g("expert_count", 2, 1024);
    used = g("expert_used_count", 1, std::min(32, experts));
    hidden = g("expert_feed_forward_length", 32, 65536);
    sharedHidden = g("expert_shared_feed_forward_length", 32, 131072);
    check(hidden % 32 == 0 && sharedHidden % 32 == 0, "Unsupported Qwen4 FFN alignment");
    stateDim = g("ssm.state_size", 16, 512);
    convWidth = g("ssm.conv_kernel", 2, 16);
    keyGroups = g("ssm.group_count", 1, 256);
    valueGroups = g("ssm.time_step_rank", 1, 256);
    check(valueGroups % keyGroups == 0 && inner() == g("ssm.inner_size", 32, 65536),
          "Invalid Qwen4 recurrent head mapping");
    idxDim = g("attention.indexer.key_length", 16, 1024);
    idxHeads = g("attention.indexer.head_count", 1, 256);
    idxTop = g("attention.indexer.top_k", 1, 1048576);
    check(rot <= idxDim, "Qwen4 indexer RoPE exceeds its head");
    epsilon = number("attention.layer_norm_rms_epsilon", 0);
    theta = number("rope.freq_base", 10000);
    check(epsilon > 0 && epsilon < .1f && theta >= 100 && theta <= 1e10f,
          "Invalid Qwen4 numeric scale");
    attentionScale = number("attention.scale", 0);
    if (attentionScale == 0)
        attentionScale = 1 / std::sqrt(float(head));
    check(std::isfinite(attentionScale) && attentionScale > 0 && attentionScale < 100,
          "Invalid Qwen4 attention scale");
    check(number("expert_weights_scale", 1) == 1,
          "Non-default Qwen4 expert weight scaling is not supported");
    check(number("expert_weights_norm", 1) == 1, "Qwen4 routed weights must be normalized");
    check(number("rope.scaling.factor", 1) == 1, "Non-default Qwen4 RoPE scaling is not supported");
    auto scale = strings[p + "rope.scaling.type"];
    check(scale.empty() || scale == "none", "Unsupported Qwen4 RoPE scaling");
    auto rec = arrays[p + "attention.recurrent_layers"],
         pools = arrays[p + "attention.compress_ratios"];
    if (rec.empty()) {
        int interval = g("full_attention_interval", 1, layers, 4);
        for (int i = 0; i < totalLayers; i++)
            rec.push_back(i < layers && (i + 1) % interval != 0);
    }
    check(rec.size() == size_t(totalLayers) && pools.size() == size_t(totalLayers),
          "Qwen4 layer schedule mismatch");
    uint64_t poolSize = 0;
    for (auto pool : pools)
        if (pool) {
            if (poolSize)
                check(pool == poolSize, "Qwen4 QSA pool sizes must match across layers");
            poolSize = pool;
        }
    auto ple = arrays[p + "ple.layers"];
    if (!ple.empty()) {
        check(ple.size() == 1 && ple[0] < uint64_t(layers) && rec[ple[0]] == 1,
              "Unsupported Qwen4 PLE placement");
        pleLayer = int(ple[0]);
        pleNgram = g("ple.ngram_size", 2, 16);
        plePerGram = g("ple.heads_per_ngram", 1, 64);
        pleHeads = (pleNgram - 1) * plePerGram;
        pleDim = g("embedding_length_per_layer_input", 1, 16384);
        check(pleHeads * pleDim == dim, "Qwen4 PLE input dimension mismatch");
        pleConv = g("ple.conv_kernel", 1, 32);
        pleEos = g("ple.eos_token_id", 0, vocabSize - 1);
        multipliers = arrays[p + "ple.layer_multipliers"];
        offsets = arrays[p + "ple.head_offsets"];
        sizes = arrays[p + "ple.head_vocab_sizes"];
        check(multipliers.size() == size_t(pleNgram) && offsets.size() == size_t(pleHeads) &&
                  sizes.size() == offsets.size(),
              "Qwen4 PLE hash metadata is incomplete");
        for (int i = 0; i < pleHeads; i++) {
            check(sizes[i] > 0 && offsets[i] <= INT32_MAX &&
                      sizes[i] <= uint64_t(INT32_MAX) - offsets[i],
                  "Qwen4 PLE range overflow");
            for (int j = 0; j < i; j++)
                check(offsets[i] >= offsets[j] + sizes[j] || offsets[j] >= offsets[i] + sizes[i],
                      "Overlapping Qwen4 PLE heads");
        }
    }
    int align = get("general.alignment", 8, 65536, 32);
    check(!(align & (align - 1)), "Invalid GGUF alignment");
    std::unordered_map<std::string, Tensor> table;
    std::vector<std::pair<uint64_t, Tensor *>> ranges;
    for (uint64_t i = 0; i < nt; i++) {
        auto key = r.str(256);
        auto nd = r.num<uint32_t>();
        check(nd >= 1 && nd <= 3, "Invalid Qwen4 tensor rank");
        int d[3] = {1, 1, 1};
        for (uint32_t j = 0; j < nd; j++) {
            auto n = r.num<uint64_t>();
            check(n >= 1 && n <= INT32_MAX, "Qwen4 tensor dimension overflow");
            d[j] = int(n);
        }
        auto type = r.num<uint32_t>();
        auto offset = r.num<uint64_t>();
        auto stride = rowBytes(type, d[0]);
        check(uint64_t(d[1]) <= file.size / stride &&
                  uint64_t(d[2]) <= file.size / (stride * uint64_t(d[1])),
              "Qwen4 tensor size overflow");
        check(offset % align == 0 && offset < file.size, "Invalid Qwen4 tensor offset");
        auto [it, ok] = table.emplace(key, Tensor{nullptr, type, d[0], d[1], d[2], stride});
        check(ok, "Duplicate Qwen4 tensor");
        ranges.emplace_back(offset, &it->second);
    }
    uint64_t start = (r.offset(file) + align - 1) / align * align, last = start;
    std::unordered_map<uint32_t, uint64_t> counts;
    check(start <= file.size, "Truncated Qwen4 tensor index");
    std::sort(ranges.begin(), ranges.end(), [](auto &a, auto &b) { return a.first < b.first; });
    for (auto [offset, t] : ranges) {
        check(offset <= file.size - start, "Qwen4 tensor outside file");
        auto at = start + offset;
        check(at >= last && at <= file.size && t->bytes() <= file.size - at,
              "Overlapping or truncated Qwen4 weights");
        last = at + t->bytes();
        if (file.fd >= 0)
            t->data = file.base + at;
        counts[t->type] += uint64_t(t->cols) * t->rows * t->planes;
        typeMask |= 1ull << (t->type == PTQ1_0 ? 63 : t->type);
    }
    for (auto &f : formats)
        if (counts[f.id] > counts[dominant])
            dominant = f.id;
    auto take = [&](std::string key, int cols, int rows = 1, int planes = 1, bool norm = false,
                    bool grouped = false) {
        auto it = table.find(key);
        check(it != table.end(), "Qwen4 model missing " + key);
        auto t = it->second;
        bool flat = grouped && norm && cols == dim * hc && rows == 1 && planes == 1 &&
                    t.cols == dim && t.rows == hc && t.planes == 1 && t.type == F32;
        check(flat || (t.cols == cols && t.rows == rows && t.planes == planes),
              "Qwen4 tensor shape mismatch: " + key);
        if (norm) {
            check(t.type == F32, "Qwen4 normalization must be F32: " + key);
            t.cols = cols;
            t.rows = rows;
            t.planes = planes;
            t.stride = size_t(cols) * 4;
        }
        if (planes == 1)
            always += t.bytes();
        table.erase(it);
        return t;
    };
    auto weight = [&](std::string key, int cols, int rows = 1, int planes = 1, bool norm = false,
                      bool grouped = false) {
        return take(key + ".weight", cols, rows, planes, norm, grouped);
    };
    auto slice = [](Tensor t, int start, int rows) {
        check(start >= 0 && rows > 0 && start <= t.rows - rows && t.planes == 1,
              "Invalid Qwen4 fused slice");
        if (t.data)
            t.data += size_t(start) * t.stride;
        t.rows = rows;
        return t;
    };
    auto hcWeights = [&](std::string b, bool output) {
        Hc h;
        h.norm = weight(b + "_norm", dim * hc, 1, 1, true, true);
        h.up = weight(b + "_up", rank, dim * hc);
        if (!output && table.contains(b + "_down_inject.weight")) {
            auto f = weight(b + "_down_inject", dim * hc, rank + hc);
            h.down = slice(f, 0, rank);
            h.inject = slice(f, rank, hc);
        } else {
            h.down = weight(b + "_down", dim * hc, rank);
            if (!output)
                h.inject = weight(b + "_inject", dim * hc, hc);
        }
        return h;
    };
    embed = weight("token_embd", dim, vocabSize);
    output = table.contains("output.weight") ? weight("output", dim, vocabSize) : embed;
    headHc = hcWeights("output_hc", true);
    if (pleLayer >= 0) {
        auto it = table.find("per_layer_token_embd.weight");
        check(it != table.end(), "Qwen4 PLE table missing");
        int rows = it->second.rows;
        for (int h = 0; h < pleHeads; h++)
            check(offsets[h] + sizes[h] <= uint64_t(rows), "Qwen4 PLE row range exceeds table");
        pleTable = weight("per_layer_token_embd", pleDim, rows);
        always -= pleTable.bytes();
        if (table.contains("per_layer_token_embd.scale")) {
            auto t = take("per_layer_token_embd.scale", 1, 1, 1, true);
            if (t.data) {
                pleScale = *t.fp();
                check(std::isfinite(pleScale) && pleScale > 0, "Invalid PLE tensor scale");
            }
        }
    }
    blocks.resize(layers);
    for (int i = 0; i < layers; i++) {
        auto &b = blocks[i];
        auto &l = b.core;
        auto s = "blk." + std::to_string(i) + ".";
        b.att = hcWeights(s + "hc_attn", false);
        b.ffn = hcWeights(s + "hc_ffn", false);
        check(rec[i] <= 1, "Invalid Qwen4 recurrent flag");
        if (rec[i]) {
            auto &a = l.linear;
            if (table.contains(s + "attn_qkv_gate.weight")) {
                auto f = weight(s + "attn_qkv_gate", dim, channels() + inner());
                a.qkv = slice(f, 0, channels());
                a.z = slice(f, channels(), inner());
            } else {
                a.qkv = weight(s + "attn_qkv", dim, channels());
                a.z = weight(s + "attn_gate", dim, inner());
            }
            a.conv = weight(s + "ssm_conv1d", convWidth, channels(), 1, true);
            a.a = take(s + "ssm_a", valueGroups, 1, 1, true);
            a.dt = take(s + "ssm_dt.bias", valueGroups, 1, 1, true);
            if (table.contains(s + "ssm_beta_alpha.weight")) {
                auto f = weight(s + "ssm_beta_alpha", dim, valueGroups * 2);
                a.beta = slice(f, 0, valueGroups);
                a.alpha = slice(f, valueGroups, valueGroups);
            } else {
                a.beta = weight(s + "ssm_beta", dim, valueGroups);
                a.alpha = weight(s + "ssm_alpha", dim, valueGroups);
            }
            a.norm = weight(s + "ssm_norm", stateDim, 1, 1, true);
            a.out = weight(s + "ssm_out", inner(), dim);
            stateBytes +=
                uint64_t(inner()) * stateDim * 4 + uint64_t(channels()) * (convWidth - 1) * 4;
        } else {
            l.kvIndex = kvLayers++;
            l.q = weight(s + "attn_q", dim, qDim() * 2);
            l.k = weight(s + "attn_k", dim, kvDim());
            l.v = weight(s + "attn_v", dim, kvDim());
            l.out = weight(s + "attn_output", qDim(), dim);
            l.qNorm = weight(s + "attn_q_norm", head, 1, 1, true);
            l.kNorm = weight(s + "attn_k_norm", head, 1, 1, true);
            b.index.q = weight(s + "indexer.q_proj", dim, idxHeads * idxDim);
            b.index.k = weight(s + "indexer.k_proj", dim, idxDim);
            b.index.qNorm = weight(s + "indexer.q_norm", idxDim, 1, 1, true);
            b.index.kNorm = weight(s + "indexer.k_norm", idxDim, 1, 1, true);
            check(pools[i] > 1 && pools[i] <= 256 && idxTop % pools[i] == 0,
                  "Invalid Qwen4 QSA pool size");
            b.index.pool = int(pools[i]);
        }
        l.router = weight(s + "ffn_gate_inp", dim, experts);
        l.gate = weight(s + "ffn_gate_exps", dim, hidden, experts);
        l.up = weight(s + "ffn_up_exps", dim, hidden, experts);
        l.down = weight(s + "ffn_down_exps", hidden, dim, experts);
        l.sharedRouter = weight(s + "ffn_gate_inp_shexp", dim, 1, 1, true);
        l.sharedGate = weight(s + "ffn_gate_shexp", dim, sharedHidden);
        l.sharedUp = weight(s + "ffn_up_shexp", dim, sharedHidden);
        l.sharedDown = weight(s + "ffn_down_shexp", sharedHidden, dim);
        maxExpert = std::max<uint64_t>(maxExpert, l.expertBytes());
        if (i == pleLayer) {
            auto &pp = b.ple;
            pp.key = weight(s + "ple_key", dim, dim * hc);
            pp.value = weight(s + "ple_value", dim, dim);
            pp.keyNorm = weight(s + "ple_norm_key", dim * hc, 1, 1, true, true);
            pp.queryNorm = weight(s + "ple_norm_query", dim * hc, 1, 1, true, true);
            pp.convNorm = weight(s + "ple_norm_conv", dim * hc, 1, 1, true, true);
            auto ci = table.find(s + "ple_conv1d.weight");
            check(ci != table.end(), "Qwen4 PLE convolution is missing");
            if (ci->second.cols == pleConv && ci->second.rows == 1 &&
                ci->second.planes == dim * hc) {
                ci->second.rows = dim * hc;
                ci->second.planes = 1;
            }
            pp.conv = weight(s + "ple_conv1d", pleConv, dim * hc);
            check(pp.conv.type == F16 || pp.conv.type == F32, "Unsupported PLE convolution type");
            stateBytes += uint64_t(dim) * hc * (pleConv - 1) * pleNgram * 4;
        }
    }
    check(stateBytes <= (1ull << 30), "Qwen4 recurrent state exceeds mobile limit");
    for (auto &[key, t] : table) {
        bool auxiliary = false;
        for (int i = layers; i < totalLayers; i++)
            if (key.starts_with("blk." + std::to_string(i) + "."))
                auxiliary = true;
        check(auxiliary, "Unsupported Qwen4 tensor: " + key);
    }
}
int Layout::poolSize() const {
    for (const auto &b : blocks)
        if (b.core.kvIndex >= 0)
            return b.index.pool;
    throw std::runtime_error("Qwen4 requires a full attention layer");
}
uint64_t Layout::workspaceBytes() const {
    const uint64_t selected = uint64_t(idxTop) + poolSize();
    const uint64_t vectors = selected * (4ull * kvDim() + 4ull * heads + 8);
    const uint64_t indexTile = 256ull * idxDim * 6 + uint64_t(kvLayers) * idxDim * 4;
    return std::max<uint64_t>(16ull << 20, vectors + indexTile + (1ull << 20));
}
std::array<int64_t, 25> Layout::fields() const {
    return {int64_t(file.size),
            int64_t(always),
            context,
            int64_t(perToken()),
            layers,
            dim,
            experts,
            used,
            int64_t(maxExpert),
            dominant,
            vocabSize,
            int64_t(always),
            ArchCode,
            10,
            6,
            int64_t(typeMask),
            output.type,
            0,
            int64_t(stateBytes),
            kvLayers,
            0,
            int64_t(kvPerToken()),
            int64_t(indexPerPool()),
            poolSize(),
            int64_t(workspaceBytes())};
}
} // namespace stella::q4
