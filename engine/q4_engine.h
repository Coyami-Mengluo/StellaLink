#pragma once
#include "engine.h"
#include "q4_layout.h"
#include "q4_storage.h"
namespace stella::q4 {
using Trace = std::function<void(std::string_view, int, const float *, size_t)>;
class TextEngine final : public Session {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    TextEngine(int fd, const Options &options);
    ~TextEngine() override;
    std::vector<int> encode(Bytes text, std::span<const int> cuts) const override;
    Usage generate(const std::vector<int> &prompt, int limit, float temperature, uint32_t seed,
                   const Stream &emit, float topP = .9f) override;
    void clear() override;
    std::string backend() const override;
    void setTrace(Trace callback);
    StorageStats storageStats() const;
    const Floats &evaluate(std::span<const int> tokens,
                           bool final = true); // bounded diagnostic path; same CPU graph
};
} // namespace stella::q4
