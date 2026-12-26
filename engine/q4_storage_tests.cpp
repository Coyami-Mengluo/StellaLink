#include "q4_storage.h"
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <dirent.h>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

// QSA storage integration regression; no model data or real application ever
// touched. Each disk test uses a fresh, anonymous mkstemp + unlink scratch
// descriptor. argv[1] optionally names the writable scratch directory.
namespace {
using namespace stella;
using namespace stella::q4;
constexpr int Layers = 2, Context = 4096, Width = 64, Index = 32, Pool = 4;
constexpr size_t KeyBytes = size_t(Context) * Width * sizeof(Half);
constexpr size_t PoolBytes = size_t(Context / Pool) * Index * sizeof(Half);
constexpr size_t LayerBytes = 2 * KeyBytes + PoolBytes;
constexpr size_t Capacity = Layers * LayerBytes;
std::string directory = "/data/local/tmp";
struct Stop {};
void demand(bool yes, const char *message) {
    if (!yes)
        throw std::runtime_error(message);
}
struct File {
    int fd = -1;
    std::string name;
    explicit File(bool keepNamed = false) {
        std::string pattern = directory + "/stella-qsa-test-XXXXXX";
        std::vector<char> path(pattern.begin(), pattern.end());
        path.push_back(0);
        fd = mkstemp(path.data());
        demand(fd >= 0, "Cannot create test scratch");
        name = path.data();
        if (!keepNamed) {
            if (unlink(name.c_str()) != 0) {
                close(fd);
                fd = -1;
                throw std::runtime_error("Cannot unlink scratch");
            }
            name.clear();
        }
    }
    File(const File &) = delete;
    File &operator=(const File &) = delete;
    ~File() {
        if (fd >= 0)
            close(fd);
        if (!name.empty())
            unlink(name.c_str());
    }
    struct stat info() const {
        struct stat s{};
        demand(fstat(fd, &s) == 0, "fstat failed");
        return s;
    }
};
template <class F> void reject(F callback, const char *what) {
    bool caught = false;
    try {
        callback();
    } catch (const std::runtime_error &) {
        caught = true;
    }
    demand(caught, what);
}
template <class F> void stopped(F callback) {
    bool caught = false;
    try {
        callback();
    } catch (const Stop &) {
        caught = true;
    }
    demand(caught, "Cancellation callback was not honored");
}
std::vector<Half> row(int layer, int pos, int width, int kind) {
    std::vector<Half> out(width);
    for (int i = 0; i < width; i++)
        out[i] = Half((7919 * layer + 131 * pos + 17 * i + 4099 * kind) & 65535);
    return out;
}
void writeRow(QsaStore &s, int layer, int pos) {
    auto k = row(layer, pos, Width, 0), v = row(layer, pos, Width, 1);
    s.putKv(layer, pos, k.data(), v.data());
}
void writePool(QsaStore &s, int layer, int pos) {
    auto v = row(layer, pos, Index, 2);
    s.putPool(layer, pos, v.data());
}
void verifyRows(const QsaStore &s, int layer, std::span<const int> ids, bool values) {
    std::vector<Half> work;
    const Half *actual = s.selected(layer, values, ids, work);
    for (size_t i = 0; i < ids.size(); i++) {
        auto want = row(layer, ids[i], Width, values ? 1 : 0);
        demand(std::equal(want.begin(), want.end(), actual + i * Width), "K/V bits mismatch");
    }
}
void verifyPools(const QsaStore &s, int layer, int start, int n) {
    std::vector<Half> work;
    const Half *actual = s.pools(layer, start, n, work);
    for (int i = 0; i < n; i++) {
        auto want = row(layer, start + i, Index, 2);
        demand(std::equal(want.begin(), want.end(), actual + i * Index), "QSA pool bits mismatch");
    }
}
QsaStore make(int fd = -1, std::function<void()> stop = [] {}) {
    return QsaStore(Layers, Context, Width, Index, Pool, fd, std::move(stop));
}
int fdCount() {
    DIR *d = opendir("/proc/self/fd");
    demand(d, "Cannot enumerate process FDs");
    int n = 0;
    while (dirent *ent = readdir(d))
        if (std::string(ent->d_name) != "." && std::string(ent->d_name) != "..")
            n++;
    closedir(d);
    return n;
}
void testBoth(bool disk) {
    File file;
    auto s = make(disk ? file.fd : -1);
    demand(s.stats().disk == disk && s.stats().capacity == Capacity,
           "Reported storage kind/capacity mismatch");
    demand(s.stats().allocated == 0 && s.stats().readBytes == 0 && s.stats().writes == 0,
           "Not initially empty");
    const std::vector<int> contiguous = {3, 4, 5, 6}, sparse = {0, 3, 4, 5, 6, 73, Context - 1};
    for (int layer = 0; layer < Layers; layer++) {
        for (int p : sparse)
            writeRow(s, layer, p);
        for (int p = 11; p < 16; p++)
            writePool(s, layer, p);
        writePool(s, layer, Context / Pool - 1);
        verifyRows(s, layer, contiguous, false);
        verifyRows(s, layer, contiguous, true);
        verifyRows(s, layer, sparse, false);
        verifyRows(s, layer, sparse, true);
        verifyPools(s, layer, 11, 5);
        verifyPools(s, layer, Context / Pool - 1, 1);
    }
    auto stat = s.stats();
    if (disk) {
        // There are 14 row writes per layer and 6 pool writes per layer.
        // Continuous selections one call each; sparse grouped as 4 ranges.
        uint64_t written =
            Layers * (sparse.size() * 2 * Width * sizeof(Half) + 6 * Index * sizeof(Half));
        uint64_t read = Layers * ((contiguous.size() + sparse.size()) * 2 * Width * sizeof(Half) +
                                  6 * Index * sizeof(Half));
        demand(stat.writes == Layers * (sparse.size() * 2 + 6) && stat.writtenBytes == written,
               "Incorrect disk write counters");
        demand(stat.reads == Layers * (2 + 8 + 2) && stat.readBytes == read,
               "Incorrect coalesced disk read counters");
        auto diskInfo = file.info();
        demand(uint64_t(diskInfo.st_size) == Capacity, "Wrong final sparse file size");
        demand(diskInfo.st_blocks > 0 && uint64_t(diskInfo.st_blocks) * 512 == stat.allocated,
               "Sparse allocation was not reported");
        demand(stat.allocated < Capacity, "Unexpected dense allocation of sparse scratch");
    } else
        demand(stat.allocated == 0 && stat.readBytes == 0 && stat.writtenBytes == 0 &&
                   stat.reads == 0 && stat.writes == 0,
               "RAM falsely reports disk traffic");
    for (int i = 1; i <= 2; i++)
        writeRow(s, 1, i);
    for (bool values : {false, true}) {
        std::vector<Half> work;
        const Half *prefix = s.prefix(1, values, 7, work);
        for (int i = 0; i < 7; i++) {
            auto want = row(1, i, Width, values ? 1 : 0);
            demand(std::equal(want.begin(), want.end(), prefix + i * Width), "Prefix bits mismatch");
        }
    }
    s.reset();
    stat = s.stats();
    demand(stat.capacity == Capacity && stat.allocated == 0 && stat.writes == 0 &&
               stat.reads == 0 && stat.readBytes == 0 && stat.writtenBytes == 0,
           "Reset did not clear counters");
    if (disk) {
        auto info = file.info();
        demand(info.st_size == 0 && info.st_blocks == 0, "Reset did not reclaim sparse disk space");
    } else {
        std::vector<Half> work;
        int id = Context - 1;
        const auto *k = s.selected(Layers - 1, false, std::span{&id, 1}, work);
        demand(std::all_of(k, k + Width, [](Half h) { return h == 0; }),
               "RAM reset retained old K");
    }
    // Repeated reset must remain harmless, then all writes/readbacks work.
    for (int cycle = 0; cycle < 3; cycle++) {
        s.reset();
        writeRow(s, 1, cycle);
        writePool(s, 1, cycle);
        int id = cycle;
        verifyRows(s, 1, std::span{&id, 1}, false);
        verifyRows(s, 1, std::span{&id, 1}, true);
        verifyPools(s, 1, cycle, 1);
        s.reset();
        if (disk) {
            auto info = file.info();
            demand(info.st_size == 0 && info.st_blocks == 0,
                   "Repeated reset failed to release scratch");
        }
    }
}
void testBounds() {
    auto s = make();
    auto v = row(0, 0, Width, 0);
    std::vector<Half> work;
    reject([&] { s.putKv(-1, 0, v.data(), v.data()); }, "Negative layer accepted");
    reject([&] { s.putKv(Layers, 0, v.data(), v.data()); }, "End layer accepted");
    reject([&] { s.putKv(0, -1, v.data(), v.data()); }, "Negative K/V position accepted");
    reject([&] { s.putKv(0, Context, v.data(), v.data()); }, "End K/V position accepted");
    reject([&] { s.putPool(0, -1, v.data()); }, "Negative pool position accepted");
    reject([&] { s.putPool(0, Context / Pool, v.data()); }, "End pool position accepted");
    reject([&] { s.pools(0, -1, 1, work); }, "Negative pool read accepted");
    reject([&] { s.prefix(0, false, 0, work); }, "Empty KV prefix accepted");
    reject([&] { s.prefix(0, true, Context + 1, work); }, "KV prefix overflow accepted");
    reject([&] { s.prefix(Layers, true, 1, work); }, "Bad KV prefix layer accepted");
    reject([&] { s.pools(0, 0, -1, work); }, "Negative pool count accepted");
    reject([&] { s.pools(0, Context / Pool, 1, work); }, "End pool read accepted");
    reject([&] { s.pools(0, 1, std::numeric_limits<int>::max(), work); },
           "Overflow pool read accepted");
    for (auto ids :
         {std::vector<int>{}, std::vector<int>{-1}, std::vector<int>{Context},
          std::vector<int>{0, 0}, std::vector<int>{1, 0}, std::vector<int>{0, Context, 1}})
        reject([&] { s.selected(0, false, ids, work); }, "Invalid selection accepted");
}
void testLayoutOverflow() {
    auto stop = [] {};
    const int max = std::numeric_limits<int>::max();
    reject([&] { QsaStore s(0, Context, Width, Index, Pool, -1, stop); }, "Zero layers accepted");
    reject([&] { QsaStore s(1, 0, Width, Index, Pool, -1, stop); }, "Zero context accepted");
    reject([&] { QsaStore s(1, Context, Width, Index, 1, -1, stop); }, "Unit pool ratio accepted");
    reject([&] { QsaStore s(1, max, max, max, 2, -1, stop); }, "Huge K/V capacity accepted");
    reject([&] { QsaStore s(1, max, 1, max, 2, -1, stop); }, "Huge pool capacity accepted");
    reject([&] { QsaStore s(max, 4096, 4096, 32, 2, -1, stop); },
           "Huge aggregate layer capacity accepted");
}
void testScratchOwnership() {
    {
        File named(true);
        auto before = named.info();
        reject([&] { auto s = make(named.fd); }, "Named unlinked requirement bypassed");
        auto after = named.info();
        demand(before.st_size == after.st_size && before.st_ino == after.st_ino,
               "Named file touched");
    }
    {
        // A nonempty anonymous descriptor stands in for a model; never modify
        // its sentinel contents during the attempted constructor.
        File model;
        const char marker[] = "synthetic original model";
        demand(write(model.fd, marker, sizeof(marker)) == sizeof(marker),
               "Write synthetic model sentinel");
        reject([&] { auto s = make(model.fd); }, "Nonempty model-like FD accepted");
        char actual[sizeof(marker)]{};
        demand(pread(model.fd, actual, sizeof(actual), 0) == sizeof(actual) &&
                   std::memcmp(actual, marker, sizeof(marker)) == 0,
               "Rejected model-like file was modified");
    }
    {
        File file(true);
        int rd = open(file.name.c_str(), O_RDONLY | O_CLOEXEC);
        demand(rd >= 0, "Cannot open read-only test FD");
        demand(unlink(file.name.c_str()) == 0, "Cannot unlink readonly scratch");
        file.name.clear();
        try {
            reject([&] { auto s = make(rd); }, "Read-only anonymous FD accepted");
        } catch (...) {
            close(rd);
            throw;
        }
        close(rd);
        demand(file.info().st_size == 0, "Read-only scratch was modified");
    }
}
void testTruncation() {
    File file;
    auto s = make(file.fd);
    writeRow(s, 1, Context - 1);
    int id = Context - 1;
    verifyRows(s, 1, std::span{&id, 1}, true);
    // Test-owned file only: simulate an external truncate below a written
    // range, forcing EOF on read instead of dereferencing invalid memory.
    demand(ftruncate(file.fd, 0) == 0, "Test truncate failed");
    std::vector<Half> work;
    reject([&] { (void)s.selected(1, true, std::span{&id, 1}, work); },
           "Truncated K/V read succeeded");
    s.reset();
    writeRow(s, 0, 1);
    int fresh = 1;
    verifyRows(s, 0, std::span{&fresh, 1}, true);
}
void testCancel() {
    File file;
    int callback = 0, stopAt = -1;
    auto s = make(file.fd, [&] {
        if (++callback == stopAt)
            throw Stop{};
    });
    writeRow(s, 0, 0);
    writePool(s, 0, 0);
    int id = 0;
    stopAt = callback + 1;
    stopped([&] { verifyRows(s, 0, std::span{&id, 1}, false); });
    stopAt = callback + 1;
    stopped([&] { verifyPools(s, 0, 0, 1); });
    auto k = row(0, 3, Width, 0), v = row(0, 3, Width, 1);
    // Stop after key write and before V write, then verify reset/restart.
    stopAt = callback + 2;
    stopped([&] { s.putKv(0, 3, k.data(), v.data()); });
    stopAt = -1;
    s.reset();
    writeRow(s, 0, 3);
    int fresh = 3;
    verifyRows(s, 0, std::span{&fresh, 1}, false);
    verifyRows(s, 0, std::span{&fresh, 1}, true);
}
void testTiledReadCancel() {
    // A >1MiB continuous read crosses the I/O tile boundary. A sparse
    // scratch requires only a few blocks even with an apparent multi-MiB size.
    File file;
    int calls = 0, stopAt = -1;
    constexpr int rows = 512, width = 2048;
    QsaStore s(1, rows, width, 32, 2, file.fd, [&] {
        if (++calls == stopAt)
            throw Stop{};
    });
    auto first = row(0, 0, width, 0), last = row(0, rows - 1, width, 0);
    s.putKv(0, 0, first.data(), first.data());
    s.putKv(0, rows - 1, last.data(), last.data());
    std::vector<int> ids;
    for (int i = 0; i < rows; i++)
        ids.push_back(i);
    std::vector<Half> work;
    stopAt = calls + 2;
    stopped([&] { (void)s.selected(0, false, ids, work); });
    demand(s.stats().reads == 1 && s.stats().readBytes == (1u << 20),
           "Cancelled tiled read failed to preserve completed-read counters");
    stopAt = -1;
    const auto *data = s.selected(0, false, ids, work);
    demand(std::equal(first.begin(), first.end(), data) &&
               std::equal(last.begin(), last.end(), data + size_t(rows - 1) * width),
           "Tiled read boundary bits mismatch");
    demand(s.stats().reads == 3 && s.stats().readBytes == (3u << 20), "Tiled read count mismatch");
}
struct FileSizeLimit {
    struct rlimit old{};
    struct sigaction oldSignal{};
    bool savedSignal = false, changed = false;
    explicit FileSizeLimit(rlim_t limit) {
        demand(getrlimit(RLIMIT_FSIZE, &old) == 0, "Cannot read file size limit");
        demand(old.rlim_max == RLIM_INFINITY || old.rlim_max >= limit,
               "Hard file size limit too small");
        struct sigaction sa{};
        sa.sa_handler = SIG_IGN;
        sigemptyset(&sa.sa_mask);
        demand(sigaction(SIGXFSZ, &sa, &oldSignal) == 0, "Cannot ignore SIGXFSZ");
        savedSignal = true;
        auto requested = old;
        requested.rlim_cur = limit;
        if (setrlimit(RLIMIT_FSIZE, &requested) != 0) {
            sigaction(SIGXFSZ, &oldSignal, nullptr);
            savedSignal = false;
            throw std::runtime_error("Cannot set temporary file size limit");
        }
        changed = true;
    }
    ~FileSizeLimit() {
        if (changed && setrlimit(RLIMIT_FSIZE, &old) != 0)
            std::abort();
        if (savedSignal && sigaction(SIGXFSZ, &oldSignal, nullptr) != 0)
            std::abort();
    }
};
void testWriteFailure() {
    File file;
    auto s = make(file.fd);
    auto k = row(0, 0, Width, 0), v = row(0, 0, Width, 1);
    // Permit the K row and half the V row. Positional V write must either
    // fail immediately or complete partially then report EFBIG. Never fill
    // actual disk; maximum apparent size is ~512 KiB for this fixture.
    const auto limit = rlim_t(KeyBytes + Width * sizeof(Half) / 2);
    bool rejected = false;
    {
        FileSizeLimit bound(limit);
        try {
            s.putKv(0, 0, k.data(), v.data());
        } catch (const std::runtime_error &) {
            rejected = true;
        }
    } // Restore process limit and SIGXFSZ disposition before printing.
    demand(rejected, "File size limit did not surface a write failure");
    const auto info = file.info();
    demand(uint64_t(info.st_size) <= limit, "Exceeded file size limit");
    s.reset();
    demand(file.info().st_size == 0 && file.info().st_blocks == 0,
           "Failed scratch cannot be reset");
    writeRow(s, 0, 0);
    int id = 0;
    verifyRows(s, 0, std::span{&id, 1}, true);
}
void testLifecycle() {
    File file;
    int baseline = fdCount();
    for (int cycle = 0; cycle < 8; cycle++) {
        {
            auto s = make(file.fd);
            demand(fdCount() == baseline + 1, "QsaStore did not own exactly one duplicate FD");
            writeRow(s, 0, cycle);
            s.reset();
        }
        demand(fdCount() == baseline, "QsaStore leaked duplicate FD");
        demand(fcntl(file.fd, F_GETFD) >= 0, "QsaStore closed caller's descriptor");
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc > 1)
        directory = argv[1];
    int pass = 0, fail = 0;
    auto run = [&](const char *name, const std::function<void()> &test) {
        try {
            test();
            ++pass;
            std::cout << "PASS " << name << "\n";
        } catch (const std::exception &e) {
            ++fail;
            std::cout << "FAIL " << name << ": " << e.what() << "\n";
        } catch (...) {
            ++fail;
            std::cout << "FAIL " << name << ": unknown exception\n";
        }
    };
    run("RAM bit-exact selection, pool, repeated reset", [] { testBoth(false); });
    run("Disk bit-exact sparse selection, counters, physical reclamation", [] { testBoth(true); });
    run("Range and sorted-unique checks", testBounds);
    run("Invalid and overflowing storage layouts", testLayoutOverflow);
    run("Reject named, nonempty model-like and readonly FDs", testScratchOwnership);
    run("Truncated read recovery", testTruncation);
    run("Read/write cancellation and reset recovery", testCancel);
    run("Cancellation between one-MiB I/O tiles", testTiledReadCancel);
    run("Bounded EFBIG write failure and reset recovery", testWriteFailure);
    run("Duplicate FD lifecycle", testLifecycle);
    std::cout << "Qwen4 storage: " << pass << "/" << pass + fail << " PASS\n";
    return fail ? 1 : 0;
}
