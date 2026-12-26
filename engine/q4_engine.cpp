#include "q4_engine.h"
#include "cache.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
namespace stella::q4 {
namespace {
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float softplus(float x) { return std::max(0.f, x) + std::log1p(std::exp(-std::abs(x))); }
struct Recurrent {
    Floats matrix, history;
};
struct Attention {
    Floats pending;
};
std::vector<ExpertSource> sources(const Layout &w) {
    std::vector<ExpertSource> out;
    auto m = [&](Tensor t) {
        return ExpertSource::Matrix{&w.file, t, uint64_t(t.data - w.file.base)};
    };
    for (auto &b : w.blocks)
        out.push_back({m(b.core.gate), m(b.core.up), m(b.core.down)});
    return out;
}
} // namespace
struct TextEngine::Impl {
    Options opt;
    Layout w;
    std::unique_ptr<Tokenizer> tokenizer;
    Math math;
    ExpertCache cache;
    std::atomic_bool &cancel;
    std::vector<Recurrent> rec;
    std::vector<Attention> attn;
    std::unique_ptr<QsaStore> kv;
    std::vector<Half> newK, newV, newPool, keyTile, valueTile, indexTile;
    Floats poolValues, indexValues;
    Floats frequencies, trig, headScores;
    int rotaryStart = 0;
    Floats pleHistory, pleKernel, logits;
    std::vector<int> prefix;
    Trace trace;
    Impl(int fd, const Options &o, std::atomic_bool &stop)
        : opt(o), w(fd), math(o.threads, o.reference, o.packBatches, o.batchKernel),
          cache(sources(w), o.cacheMiB), cancel(stop) {
        check(o.gpu == Offload::None, "Qwen4 native CPU path only; GPU is not yet validated");
        check(o.context >= 64 && o.context <= w.context && o.batch >= 1 && o.batch <= 16 &&
                  o.cacheMiB >= 0 && o.threads >= 1 && o.threads <= 256,
              "Invalid Qwen4 settings");
        uint64_t need = w.always + w.stateBytes + w.dynamicBytes(o.context) + w.workspaceBytes() +
                        (o.kvFd < 0 ? w.storageBytes(o.context) : 0) +
                        (uint64_t(o.cacheMiB) << 20) + 8 * w.maxExpert + (384ull << 20);
#ifdef _WIN32
        if(o.autoStorage && o.kvFd<0 && o.memoryLimit && need>o.memoryLimit) {
            need-=w.storageBytes(o.context);
            opt.kvFd=0;
        }
#endif
        check(!o.memoryLimit || need <= o.memoryLimit,
              "Qwen4 native working memory exceeds budget; reduce context/cache");
        kv = std::make_unique<QsaStore>(w.kvLayers, o.context, w.kvDim(), w.idxDim, w.poolSize(),
                                        opt.kvFd, [this] { checkStop(); });
        const size_t selected = std::min<uint64_t>(o.context, uint64_t(w.idxTop) + w.poolSize());
        keyTile.reserve(selected * w.kvDim());
        valueTile.reserve(selected * w.kvDim());
        headScores.reserve(selected * w.heads);
        frequencies.resize(w.rot / 2);
        for (int i = 0; i < w.rot / 2; i++)
            frequencies[i] = std::pow(w.theta, -float(2 * i) / w.rot);
        trig.resize(size_t(o.batch + 1) * w.rot);
        indexTile.reserve(size_t(256) * w.idxDim);
        newK.resize(w.kvDim());
        newV.resize(w.kvDim());
        newPool.resize(w.idxDim);
        poolValues.resize(w.idxDim);
        indexValues.resize(size_t(256) * w.idxDim);
        rec.resize(w.layers);
        attn.resize(w.layers);
        for (int i = 0; i < w.layers; i++) {
            if (w.blocks[i].core.kvIndex < 0) {
                rec[i].matrix.resize(size_t(w.inner()) * w.stateDim);
                rec[i].history.resize(size_t(w.channels()) * (w.convWidth - 1));
            } else {
                auto &a = attn[i];
                a.pending.resize(w.idxDim);
            }
        }
        if (w.pleLayer >= 0) {
            pleHistory.resize(size_t(w.dim) * w.hc * (w.pleConv - 1) * w.pleNgram);
            pleKernel.resize(size_t(w.dim) * w.hc * w.pleConv);
            for (int i = 0; i < w.dim * w.hc; i++)
                unpack(w.blocks[w.pleLayer].ple.conv, i, pleKernel.data() + size_t(i) * w.pleConv);
        }
        logits.resize(w.vocabSize);
        prefix.reserve(o.context);
    }
    Tokenizer &tok() {
        if (!tokenizer)
            tokenizer = std::make_unique<Tokenizer>(std::move(w.vocab));
        return *tokenizer;
    }
    void checkStop() {
        if (cancel.load(std::memory_order_relaxed))
            throw Cancelled{};
    }
    void dump(std::string_view name, int layer, const Floats &v) {
        if (trace)
            trace(name, layer, v.data(), v.size());
    }
    void normStreams(const float *x, const Tensor &norm, float *y, int n) {
        for (int s = 0; s < n * w.hc; s++)
            rms(x + s * w.dim, norm.fp() + (s % w.hc) * w.dim, y + s * w.dim, w.dim, w.epsilon);
    }
    Floats hcMix(const Hc &h, const Floats &x, int n, Floats &inject, int layer) {
        int hd = w.dim * w.hc;
        Floats xn(x.size()), lo(size_t(n) * w.rank), gate(x.size()), mixed(size_t(n) * w.dim);
        normStreams(x.data(), h.norm, xn.data(), n);
        dump("hc_norm", layer, xn);
        math.linear(h.down, xn.data(), lo.data(), n);
        dump("hc_lo_raw", layer, lo);
        for (float &v : lo) {
            v /= w.hc;
            v *= sigmoid(v);
        }
        dump("hc_lo_silu", layer, lo);
        math.linear(h.up, lo.data(), gate.data(), n);
        dump("hc_gate", layer, gate);
        if (h.inject.planes) {
            inject.resize(size_t(n) * w.hc);
            math.linear(h.inject, xn.data(), inject.data(), n);
            for (float &v : inject)
                v /= w.hc;
            dump("hc_inject", layer, inject);
        }
        for (int s = 0; s < n; s++)
            for (int d = 0; d < w.dim; d++) {
                float v = 0;
                for (int hidx = 0; hidx < w.hc; hidx++) {
                    int at = s * hd + hidx * w.dim + d;
                    v += xn[at] * sigmoid(gate[at]);
                }
                mixed[s * w.dim + d] = v / w.hc;
            }
        dump("hc_mixed", layer, mixed);
        return mixed;
    }
    void hcCombine(Floats &x, const Floats &out, const Floats &inject, int n, int layer) {
        for (int s = 0; s < n; s++)
            for (int h = 0; h < w.hc; h++) {
                float scale = 2 * sigmoid(inject[s * w.hc + h]);
                for (int d = 0; d < w.dim; d++)
                    x[(s * w.hc + h) * w.dim + d] += scale * out[s * w.dim + d];
            }
        dump("hc_combine", layer, x);
    }
    // All attention blocks share the rotary frequencies and pool size. Slot
    // zero covers a pool that started before this batch but completes in it.
    void prepareRotary(int pos, int n) {
        rotaryStart = pos;
        const int pool = w.poolSize();
        const bool priorPool = (pos % pool) && (pos % pool + n >= pool);
        for (int s = priorPool ? -1 : 0; s < n; s++) {
            int t = s < 0 ? pos - pos % pool : pos + s;
            auto dest = trig.data() + (s + 1) * w.rot;
            for (int j = 0; j < w.rot / 2; j++) {
                float angle = t * frequencies[j];
                dest[2 * j] = std::cos(angle);
                dest[2 * j + 1] = std::sin(angle);
            }
        }
    }
    void rope(float *x, int pos) const {
        auto table = trig.data() + std::max(0, pos - rotaryStart + 1) * w.rot;
        for (int j = 0; j < w.rot / 2; j++) {
            float c = table[2 * j], s = table[2 * j + 1];
            float a = x[j], b = x[j + w.rot / 2];
            x[j] = a * c - b * s;
            x[j + w.rot / 2] = a * s + b * c;
        }
    }
    void ple(Floats &x, std::span<const int> tokens, int layer) {
        int n = int(tokens.size()), hd = w.dim * w.hc, hist = (w.pleConv - 1) * w.pleNgram;
        Floats emb(size_t(n) * w.dim);
        std::vector<int> context(w.pleNgram);
        for (int s = 0; s < n; s++) {
            context[0] = tokens[s];
            bool cut = false;
            for (int j = 1; j < w.pleNgram; j++) {
                int t =
                    s - j >= 0
                        ? tokens[s - j]
                        : (int(prefix.size()) + s - j >= 0 ? prefix[prefix.size() + s - j] : -1);
                cut = cut || t < 0 || t == w.pleEos;
                context[j] = cut ? w.pleEos : t;
            }
            for (int ng = 2; ng <= w.pleNgram; ng++) {
                uint64_t hash = uint64_t(context[0]) * w.multipliers[0];
                for (int j = 1; j < ng; j++)
                    hash ^= uint64_t(context[j]) * w.multipliers[j];
                for (int g = 0; g < w.plePerGram; g++) {
                    int h = (ng - 2) * w.plePerGram + g;
                    uint64_t row = hash % w.sizes[h] + w.offsets[h];
                    auto dst = emb.data() + s * w.dim + h * w.pleDim;
                    unpack(w.pleTable, int(row), dst);
                    if (w.pleScale != 1)
                        for (int d = 0; d < w.pleDim; d++)
                            dst[d] *= w.pleScale;
                }
            }
        }
        dump("ple_embd", -1, emb);
        auto &p = w.blocks[layer].ple;
        Floats k(size_t(n) * hd), q(k.size()), v(size_t(n) * w.dim), gated(k.size()),
            normal(k.size()), conv(k.size());
        math.linear(p.key, emb.data(), k.data(), n);
        math.linear(p.value, emb.data(), v.data(), n);
        normStreams(k.data(), p.keyNorm, k.data(), n);
        normStreams(x.data(), p.queryNorm, q.data(), n);
        for (int s = 0; s < n; s++)
            for (int h = 0; h < w.hc; h++) {
                int at = (s * w.hc + h) * w.dim;
                float score = dot(k.data() + at, q.data() + at, w.dim) / std::sqrt(float(w.dim));
                float sign = (score > 0) - (score < 0);
                float gate = sigmoid(sign * std::sqrt(std::max(1e-6f, std::abs(score))));
                for (int d = 0; d < w.dim; d++)
                    gated[at + d] = gate * v[s * w.dim + d];
            }
        dump("ple_gated_value", layer, gated);
        normStreams(gated.data(), p.convNorm, normal.data(), n);
        math.pool.parallel(hd, [&](int lo, int hi) {
            for (int c = lo; c < hi; c++) {
                float *past = hist ? pleHistory.data() + size_t(c) * hist : nullptr;
                const float *kernel = pleKernel.data() + size_t(c) * w.pleConv;
                for (int s = 0; s < n; s++) {
                    float value = normal[s * hd + c] * kernel[w.pleConv - 1];
                    for (int j = 0; j < w.pleConv - 1; j++)
                        value += past[j * w.pleNgram] * kernel[j];
                    for (int j = 1; j < hist; j++)
                        past[j - 1] = past[j];
                    if (hist)
                        past[hist - 1] = normal[s * hd + c];
                    conv[s * hd + c] = value * sigmoid(value);
                }
            }
        });
        dump("ple_conv_out", layer, conv);
        for (size_t i = 0; i < x.size(); i++)
            x[i] += gated[i] + conv[i];
        dump("ple_output", layer, x);
    }
    Floats recurrent(int layer, const Floats &input, int n) {
        const auto &a = w.blocks[layer].core.linear;
        auto &st = rec[layer];
        int channels = w.channels(), inner = w.inner(), width = w.convWidth, d = w.stateDim,
            kd = w.keyGroups * d, groups = w.valueGroups;
        Floats mixed(size_t(n) * channels), z(size_t(n) * inner), alpha(size_t(n) * groups),
            beta(alpha.size()), result(z.size()), out(size_t(n) * w.dim);
        math.linear(a.qkv, input.data(), mixed.data(), n);
        math.linear(a.z, input.data(), z.data(), n);
        math.linear(a.alpha, input.data(), alpha.data(), n);
        math.linear(a.beta, input.data(), beta.data(), n);
        dump("linear_attn_qkv_mixed", layer, mixed);
        dump("z", layer, z);
        math.pool.parallel(channels, [&](int lo, int hi) {
            for (int c = lo; c < hi; c++) {
                float *past = st.history.data() + c * (width - 1);
                auto kernel = a.conv.fp() + c * width;
                for (int s = 0; s < n; s++) {
                    float raw = mixed[s * channels + c];
                    float value = dot(past, kernel, width - 1) + raw * kernel[width - 1];
                    for (int j = 1; j < width - 1; j++)
                        past[j - 1] = past[j];
                    past[width - 2] = raw;
                    mixed[s * channels + c] = value * sigmoid(value);
                }
            }
        });
        dump("conv_output_silu", layer, mixed);
        for (int s = 0; s < n; s++)
            for (int j = 0; j < 2 * kd; j += d) {
                float *x = mixed.data() + s * channels + j;
                float scale = 1 / std::sqrt(dot(x, x, d) + w.epsilon);
                for (int aidx = 0; aidx < d; aidx++)
                    x[aidx] *= scale;
            }
        math.pool.parallel(groups, [&](int lo, int hi) {
            for (int h = lo; h < hi; h++) {
                auto matrix = st.matrix.data() + size_t(h) * d * d;
                int kh = h % w.keyGroups;
                for (int s = 0; s < n; s++) {
                    const float *data = mixed.data() + s * channels;
                    const float *q = data + kh * d, *k = q + kd, *v = data + 2 * kd + h * d;
                    int at = s * groups + h;
                    float decay = std::exp(a.a.fp()[h] * softplus(alpha[at] + a.dt.fp()[h]));
                    float rate = sigmoid(beta[at]);
                    float *y = result.data() + at * d;
                    for (int c = 0; c < d; c++) {
                        auto row = matrix + c * d;
                        float change = rate * (v[c] - decay * dot(row, k, d));
                        for (int j = 0; j < d; j++)
                            row[j] = decay * row[j] + change * k[j];
                        y[c] = dot(row, q, d) / std::sqrt(float(d));
                    }
                    rms(y, a.norm.fp(), y, d, w.epsilon);
                    for (int j = 0; j < d; j++)
                        y[j] *= sigmoid(z[at * d + j]);
                }
            }
        });
        dump("final_output", layer, result);
        math.linear(a.out, result.data(), out.data(), n);
        dump("linear_attn_out", layer, out);
        return out;
    }
    Floats attention(int layer, const Floats &input, int n) {
        auto &b = w.blocks[layer];
        auto &l = b.core;
        auto &cache = attn[layer];
        int pos = int(prefix.size()), kd = w.kvDim(), qd = w.qDim(), d = w.head, ip = b.index.pool;
        // Before any complete pool can be excluded, all causal rows are
        // selected. Still maintain pooled keys for subsequent sparse steps.
        bool needQuery = trace || (pos + n) / ip > w.idxTop / ip;
        Floats q(size_t(n) * qd * 2), k(size_t(n) * kd), v(k.size()),
            iq(needQuery ? size_t(n) * w.idxHeads * w.idxDim : 0), ik(size_t(n) * w.idxDim), out(size_t(n) * qd),
            projected(size_t(n) * w.dim);
        math.linear(l.q, input.data(), q.data(), n);
        math.linear(l.k, input.data(), k.data(), n);
        math.linear(l.v, input.data(), v.data(), n);
        if (needQuery)
            math.linear(b.index.q, input.data(), iq.data(), n);
        math.linear(b.index.k, input.data(), ik.data(), n);
        dump("Qcur_full", layer, q);
        std::vector<int> previousRows, rows, picks;
        if (kv->disk() && needQuery)
            previousRows.reserve(std::min<uint64_t>(opt.context, uint64_t(w.idxTop) + ip));
        for (int s = 0; s < n; s++) {
            checkStop();
            int t = pos + s, len = t + 1, npool = len / ip;
            for (int h = 0; h < w.heads; h++) {
                auto x = q.data() + s * qd * 2 + h * d * 2;
                rms(x, l.qNorm.fp(), x, d, w.epsilon);
                rope(x, t);
            }
            for (int h = 0; h < w.kvHeads; h++) {
                auto x = k.data() + s * kd + h * d;
                rms(x, l.kNorm.fp(), x, d, w.epsilon);
                rope(x, t);
            }
            for (int j = 0; j < kd; j++) {
                newK[j] = asHalf(k[s * kd + j]);
                newV[j] = asHalf(v[s * kd + j]);
            }
            kv->putKv(l.kvIndex, t, newK.data(), newV.data());
            for (int j = 0; j < w.idxDim; j++)
                cache.pending[j] += halfFloat(asHalf(ik[s * w.idxDim + j]));
            if (len % ip == 0) {
                float *dest = poolValues.data();
                for (int j = 0; j < w.idxDim; j++) {
                    dest[j] = cache.pending[j] / ip;
                    cache.pending[j] = 0;
                }
                rms(dest, b.index.kNorm.fp(), dest, w.idxDim, w.epsilon);
                rope(dest, len - ip);
                for (int j = 0; j < w.idxDim; j++)
                    newPool[j] = asHalf(dest[j]);
                kv->putPool(l.kvIndex, npool - 1, newPool.data());
            }
            int keep = std::min(npool, w.idxTop / ip);
            const bool full = keep == npool;
            float *query = nullptr;
            if (!full || trace) {
                query = iq.data() + size_t(s) * w.idxHeads * w.idxDim;
                for (int h = 0; h < w.idxHeads; h++) {
                    auto x = query + h * w.idxDim;
                    rms(x, b.index.qNorm.fp(), x, w.idxDim, w.epsilon);
                    rope(x, t);
                }
            }
            rows.clear();
            if (!full) {
                picks.resize(npool);
                std::iota(picks.begin(), picks.end(), 0);
                Floats scores(npool);
                for (int first = 0; first < npool; first += 256) {
                    checkStop();
                    const int count = std::min(256, npool - first);
                    auto data = kv->pools(l.kvIndex, first, count, indexTile);
                    for (int j = 0; j < count * w.idxDim; j++)
                        indexValues[j] = halfFloat(data[j]);
                    for (int p = 0; p < count; p++)
                        for (int h = 0; h < w.idxHeads; h++)
                            scores[first + p] +=
                                std::max(0.f,
                                         dot(query + h * w.idxDim,
                                             indexValues.data() + size_t(p) * w.idxDim, w.idxDim)) /
                                std::sqrt(float(w.idxDim));
                }
                if (trace && layer == 3)
                    dump("indexer_scores", layer, scores);
                std::partial_sort(picks.begin(), picks.begin() + keep, picks.end(),
                                  [&](int a, int b) {
                                      return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
                                  });
                picks.resize(keep);
                std::sort(picks.begin(), picks.end());
                rows.reserve(keep * ip + ip);
                for (int p : picks)
                    for (int j = 0; j < ip; j++)
                        rows.push_back(p * ip + j);
                for (int j = npool * ip; j < len; j++)
                    rows.push_back(j);
            }
            const size_t count = full ? size_t(len) : rows.size();
            if (trace && layer == 3) {
                Floats selected(count);
                if (full) std::iota(selected.begin(), selected.end(), 0);
                else std::copy(rows.begin(), rows.end(), selected.begin());
                dump("indexer_selected", layer, selected);
            }
            const Half *selectedK, *selectedV;
            // Within one layer/batch a causal selection often only appends the
            // current token. Keep the bounded selection tile, not all history.
            // Any changed pool/top-k membership invalidates this fast path.
            const bool append = kv->disk() && s > 0 &&
                (full || (!previousRows.empty() && count == previousRows.size() + 1 && rows.back() == t &&
                          std::equal(previousRows.begin(), previousRows.end(), rows.begin())));
            if (append) {
                keyTile.insert(keyTile.end(), newK.begin(), newK.end());
                valueTile.insert(valueTile.end(), newV.begin(), newV.end());
                selectedK = keyTile.data();
                selectedV = valueTile.data();
            } else if (full) {
                selectedK = kv->prefix(l.kvIndex, false, len, keyTile);
                selectedV = kv->prefix(l.kvIndex, true, len, valueTile);
            } else {
                selectedK = kv->selected(l.kvIndex, false, rows, keyTile);
                selectedV = kv->selected(l.kvIndex, true, rows, valueTile);
            }
            if (kv->disk() && !full)
                previousRows.assign(rows.begin(), rows.end());
            headScores.resize(count * w.heads);
            math.pool.parallel(w.heads, [&](int lo, int hi) {
                for (int h = lo; h < hi; h++) {
                    auto query = q.data() + s * qd * 2 + h * d * 2;
                    int kh = h / (w.heads / w.kvHeads);
                    auto scores = std::span(headScores).subspan(h * count, count);
                    for (size_t r = 0; r < count; r++) {
                        auto key = selectedK + r * kd + kh * d;
                        float value = 0;
                        for (int j = 0; j < d; j++)
                            value += query[j] * halfFloat(key[j]);
                        scores[r] = value * w.attentionScale;
                    }
                    softmax(scores.data(), int(scores.size()));
                    auto y = out.data() + s * qd + h * d;
                    for (size_t r = 0; r < count; r++) {
                        auto value = selectedV + r * kd + kh * d;
                        for (int j = 0; j < d; j++)
                            y[j] += scores[r] * halfFloat(value[j]);
                    }
                    for (int j = 0; j < d; j++)
                        y[j] *= sigmoid(query[d + j]);
                }
            });
        }
        dump("indexer_k_raw", layer, ik);
        dump("indexer_q", layer, iq);
        if (trace && layer == 3) {
            int count = (pos + n) / ip;
            Floats pooled(size_t(count) * w.idxDim);
            for (int first = 0; first < count; first += 256) {
                int n = std::min(256, count - first);
                auto data = kv->pools(l.kvIndex, first, n, indexTile);
                for (int j = 0; j < n * w.idxDim; j++)
                    pooled[size_t(first) * w.idxDim + j] = halfFloat(data[j]);
            }
            dump("indexer_pool_keys", layer, pooled);
        }
        dump("attn_gated", layer, out);
        math.linear(l.out, out.data(), projected.data(), n);
        dump("attn_out", layer, projected);
        return projected;
    }
    Floats ffn(const Tensor &gate, const Tensor &up, const Tensor &down, const float *input,
               int n) {
        Floats g(size_t(n) * gate.rows), u(g.size()), out(size_t(n) * w.dim);
        math.linear(gate, input, g.data(), n);
        math.linear(up, input, u.data(), n);
        for (size_t i = 0; i < g.size(); i++)
            g[i] = g[i] * sigmoid(g[i]) * u[i];
        math.linear(down, g.data(), out.data(), n);
        return out;
    }
    Floats experts(int layer, const Floats &input, int n, Usage &usage) {
        const auto &l = w.blocks[layer].core;
        Floats scores(size_t(n) * w.experts);
        math.linear(l.router, input.data(), scores.data(), n);
        struct Job {
            int token;
            float weight;
        };
        std::vector<std::vector<Job>> jobs(w.experts);
        std::vector<int> order, ids(w.experts);
        for (int s = 0; s < n; s++) {
            auto row = scores.data() + s * w.experts;
            for (int j = 0; j < w.experts; j++)
                check(std::isfinite(row[j]), "Invalid Qwen4 routing logits");
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin() + w.used, ids.end(), [&](int a, int b) {
                return row[a] == row[b] ? a < b : row[a] > row[b];
            });
            Floats selected(w.used);
            for (int j = 0; j < w.used; j++)
                selected[j] = row[ids[j]];
            softmax(selected.data(), w.used);
            for (int j = 0; j < w.used; j++) {
                int e = ids[j];
                if (jobs[e].empty())
                    order.push_back(e);
                jobs[e].push_back({s, selected[j]});
            }
        }
        cache.prepare(layer, order);
        std::deque<ExpertCache::Ticket> tickets;
        size_t queued = 0;
        auto prefetch = [&] {
            while (queued < order.size() && tickets.size() < 5)
                tickets.emplace_back(cache.request(layer, order[queued++], usage));
        };
        // Overlap the first reads with the shared expert. Keep deterministic
        // consumption/accumulation order and the same five-ticket limit.
        prefetch();
        auto out = ffn(l.sharedGate, l.sharedUp, l.sharedDown, input.data(), n);
        for (int s = 0; s < n; s++) {
            float factor = sigmoid(dot(input.data() + s * w.dim, l.sharedRouter.fp(), w.dim));
            for (int j = 0; j < w.dim; j++)
                out[s * w.dim + j] *= factor;
        }
        Floats subset;
        for (int e : order) {
            checkStop();
            prefetch();
            auto weights = cache.get(layer, tickets.front());
            tickets.pop_front();
            auto &job = jobs[e];
            // Jobs were appended in token order. The decode path and any
            // contiguous prefill group can consume the original rows in place.
            auto source = input.data() + job.front().token * w.dim;
            if (job.back().token - job.front().token + 1 != int(job.size())) {
                subset.resize(job.size() * w.dim);
                for (size_t s = 0; s < job.size(); s++)
                    std::copy_n(input.data() + job[s].token * w.dim, w.dim, subset.data() + s * w.dim);
                source = subset.data();
            }
            auto y = ffn(weights->gate, weights->up, weights->down, source, int(job.size()));
            for (size_t s = 0; s < job.size(); s++)
                for (int j = 0; j < w.dim; j++)
                    out[job[s].token * w.dim + j] += job[s].weight * y[s * w.dim + j];
        }
        usage.cacheBytes = cache.allocated;
        dump("ffn_out", layer, out);
        return out;
    }
    void forward(std::span<const int> tokens, bool final, Usage &usage) {
        int n = int(tokens.size());
        check(n >= 1 && n <= opt.batch && prefix.size() + n <= size_t(opt.context),
              "Qwen4 batch exceeds context");
        prepareRotary(int(prefix.size()), n);
        Floats x(size_t(n) * w.hc * w.dim), e(w.dim);
        for (int s = 0; s < n; s++) {
            check(tokens[s] >= 0 && tokens[s] < w.vocabSize, "Invalid Qwen4 token");
            unpack(w.embed, tokens[s], e.data());
            for (int h = 0; h < w.hc; h++)
                std::copy(e.begin(), e.end(), x.begin() + (s * w.hc + h) * w.dim);
        }
        dump("inp_embd", -1, x);
        for (int i = 0; i < w.layers; i++) {
            checkStop();
            usage.layer = i;
            if (i == w.pleLayer)
                ple(x, tokens, i);
            Floats injection;
            auto y = hcMix(w.blocks[i].att, x, n, injection, i);
            auto result = w.blocks[i].core.kvIndex < 0 ? recurrent(i, y, n) : attention(i, y, n);
            hcCombine(x, result, injection, n, i);
            y = hcMix(w.blocks[i].ffn, x, n, injection, i);
            result = experts(i, y, n, usage);
            hcCombine(x, result, injection, n, i);
            dump("l_last", i, x);
        }
        if (final) {
            Floats last(x.end() - w.hc * w.dim, x.end()), unused;
            auto y = hcMix(w.headHc, last, 1, unused, -1);
            math.linear(w.output, y.data(), logits.data(), 1);
            dump("result_output", -1, logits);
        }
        prefix.insert(prefix.end(), tokens.begin(), tokens.end());
        usage.kvStorageBytes = kv->stats().allocated;
        // Layer progress belongs only to an in-flight forward pass. Text emission
        // happens afterwards; a stale final layer must not hide streamed output.
        usage.layer = 0;
    }
    void clear() {
        kv->reset();
        prefix.clear();
        for (auto &r : rec) {
            std::fill(r.matrix.begin(), r.matrix.end(), 0);
            std::fill(r.history.begin(), r.history.end(), 0);
        }
        for (auto &a : attn)
            std::fill(a.pending.begin(), a.pending.end(), 0);
        std::fill(pleHistory.begin(), pleHistory.end(), 0);
    }
};
TextEngine::TextEngine(int fd, const Options &o) : impl(std::make_unique<Impl>(fd, o, cancel)) {}
TextEngine::~TextEngine() = default;
std::vector<int> TextEngine::encode(Bytes text, std::span<const int> cuts) const {
    return impl->tok().encode(text, cuts);
}
void TextEngine::clear() { impl->clear(); }
std::string TextEngine::backend() const {
    return "Stella Qwen4 CPU / " + impl->math.backend() + " / native HC+QSA+PLE (no MTP) / " +
           (impl->kv->stats().disk ? "KV storage + QSA pools" : "KV RAM + QSA pools");
}
Usage TextEngine::generate(const std::vector<int> &prompt, int limit, float temp, uint32_t seed,
                           const Stream &emit, float topP) {
    // Hybrid recurrent histories cannot be rewound from a prefix length alone,
    // but can safely extend an exact intact prefix.
    auto &past = impl->prefix;
    if (prompt.size() <= past.size() || !std::equal(past.begin(), past.end(), prompt.begin()))
        impl->clear();
    Usage usage;
    try {
        auto result = generateText(
            impl->opt, impl->tok(), impl->prefix, impl->logits, cancel, prompt, limit, temp, seed,
            emit,
            [&](std::span<const int> ids, bool final, Usage &u) { impl->forward(ids, final, u); },
            usage, topP);
        if (result.cancelled)
            impl->clear();
        result.kvStorageBytes = impl->kv->stats().allocated;
        return result;
    } catch (...) {
        // A partially written row cannot be resumed. Preserve the inference
        // error while attempting to reclaim anonymous backing immediately.
        try {
            impl->clear();
        } catch (...) {
        }
        throw;
    }
}
StorageStats TextEngine::storageStats() const { return impl->kv->stats(); }
void TextEngine::setTrace(Trace cb) { impl->trace = std::move(cb); }
const Floats &TextEngine::evaluate(std::span<const int> tokens, bool final) {
    Usage u;
    impl->forward(tokens, final, u);
    return impl->logits;
}
} // namespace stella::q4
