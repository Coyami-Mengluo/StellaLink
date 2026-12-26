#pragma once
#include "kv_store.h"
#include "math.h"
#include <algorithm>
#include <functional>
namespace stella::q4 {
struct StorageStats {
    uint64_t capacity = 0, allocated = 0, readBytes = 0, writtenBytes = 0, reads = 0, writes = 0;
    bool disk = false;
};
// One session-private KvStore. Only actual causal rows are written; distant
// layer offsets remain sparse. No model or named file can become scratch.
class QsaStore {
    KvStore store;
    int layers, context, width, indexWidth, pool;
    size_t keyBytes, poolBytes, layerBytes;
    mutable uint64_t readBytes = 0, reads = 0;
    uint64_t writtenBytes = 0, writes = 0;
    std::function<void()> checkpoint;
    static constexpr size_t IoTile = 1u << 20;
    size_t base(int layer) const {
        check(layer >= 0 && layer < layers, "Qwen4 KV layer out of bounds");
        return size_t(layer) * layerBytes;
    }
    void read(size_t offset, void *out, size_t count) const {
        auto dest = static_cast<byte *>(out);
        while (count) {
            checkpoint();
            auto n = std::min(count, IoTile);
            store.get(offset, dest, n);
            if (store.disk()) {
                readBytes += n;
                reads++;
            }
            offset += n;
            dest += n;
            count -= n;
        }
    }
    const Half *view(size_t offset, size_t count, std::vector<Half> &tile) const {
        if (!store.disk())
            return store.view(offset, count, tile);
        tile.resize(count);
        read(offset, tile.data(), count * sizeof(Half));
        return tile.data();
    }
    void write(size_t offset, const void *data, size_t count) {
        checkpoint();
        store.put(offset, data, count);
        if (store.disk()) {
            writtenBytes += count;
            writes++;
        }
    }

  public:
    QsaStore(int layerCount, int capacity, int kvWidth, int idxWidth, int ratio, int scratch,
             std::function<void()> stop)
        : layers(layerCount), context(capacity), width(kvWidth), indexWidth(idxWidth), pool(ratio),
          checkpoint(std::move(stop)) {
        check(layers > 0 && context >= 1 && width > 0 && indexWidth > 0 && pool > 1,
              "Invalid Qwen4 KV layout");
        constexpr uint64_t limit = 1ull << 42;
        check(uint64_t(context) <= limit / (uint64_t(width) * sizeof(Half)),
              "Qwen4 KV capacity overflow");
        keyBytes = size_t(context) * width * sizeof(Half);
        check(uint64_t(context / pool) <= limit / (uint64_t(indexWidth) * sizeof(Half)),
              "Qwen4 index capacity overflow");
        poolBytes = size_t(context / pool) * indexWidth * sizeof(Half);
        check(keyBytes <= limit / 2 && poolBytes <= limit - 2 * keyBytes,
              "Qwen4 KV layout too large");
        layerBytes = 2 * keyBytes + poolBytes;
        check(layerBytes && layerBytes <= limit / uint64_t(layers),
              "Qwen4 KV layer capacity overflow");
        store.init(layerBytes * layers, scratch);
    }
    void putKv(int layer, int pos, const Half *keys, const Half *values) {
        check(pos >= 0 && pos < context, "Qwen4 KV position out of bounds");
        auto at = base(layer) + size_t(pos) * width * sizeof(Half);
        write(at, keys, size_t(width) * sizeof(Half));
        write(at + keyBytes, values, size_t(width) * sizeof(Half));
    }
    void putPool(int layer, int pos, const Half *values) {
        check(pos >= 0 && pos < context / pool, "Qwen4 index pool out of bounds");
        write(base(layer) + 2 * keyBytes + size_t(pos) * indexWidth * sizeof(Half), values,
              size_t(indexWidth) * sizeof(Half));
    }
    const Half *pools(int layer, int first, int count, std::vector<Half> &tile) const {
        check(first >= 0 && count >= 0 && first <= context / pool &&
                  count <= context / pool - first,
              "Qwen4 index read out of bounds");
        return view(base(layer) + 2 * keyBytes + size_t(first) * indexWidth * sizeof(Half),
                    size_t(count) * indexWidth, tile);
    }
    const Half *prefix(int layer, bool values, int length, std::vector<Half> &tile) const {
        check(length > 0 && length <= context, "Qwen4 KV prefix out of bounds");
        return view(base(layer) + (values ? keyBytes : 0), size_t(length) * width, tile);
    }
    const Half *selected(int layer, bool values, std::span<const int> ids,
                         std::vector<Half> &tile) const {
        check(!ids.empty() && ids.front() >= 0 && ids.back() < context,
              "Qwen4 KV selection out of bounds");
        for (size_t i = 1; i < ids.size(); i++)
            check(ids[i] > ids[i - 1], "Qwen4 KV selection is not sorted and unique");
        auto offset = base(layer) + (values ? keyBytes : 0);
        if (size_t(ids.back() - ids.front() + 1) == ids.size())
            return view(offset + size_t(ids.front()) * width * sizeof(Half), ids.size() * width,
                        tile);
        tile.resize(ids.size() * width);
        for (size_t i = 0; i < ids.size();) {
            size_t next = i + 1;
            while (next < ids.size() && ids[next] == ids[next - 1] + 1)
                next++;
            read(offset + size_t(ids[i]) * width * sizeof(Half), tile.data() + i * width,
                 (next - i) * width * sizeof(Half));
            i = next;
        }
        return tile.data();
    }
    void reset() {
        store.reset();
        readBytes = writtenBytes = reads = writes = 0;
    }
    bool disk() const { return store.disk(); }
    StorageStats stats() const {
        return {layerBytes * layers, store.allocatedBytes(), readBytes, writtenBytes, reads, writes,
                store.disk()};
    }
};
} // namespace stella::q4
