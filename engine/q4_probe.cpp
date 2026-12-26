#include "q4_engine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/resource.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
int main(int argc, char **argv) {
    try {
        stella::check(argc >= 2, "model.gguf [comma separated tokens] [output-prefix]");
#ifdef _WIN32
        int fd = _open(argv[1], _O_RDONLY | _O_BINARY | _O_NOINHERIT);
#else
        int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
#endif
        stella::check(fd >= 0, "Cannot open model");
        stella::q4::Layout w(fd, false);
        printf("LAYOUT layers=%d dim=%d always=%llu state=%llu PLErows=%d\n", w.layers, w.dim,
               (unsigned long long)w.always, (unsigned long long)w.stateBytes, w.pleTable.rows);
        fflush(stdout);
        if (argc < 3) {
            close(fd);
            return 0;
        }
        stella::Options opt;
        opt.context = 4096;
        opt.threads = 4;
        opt.batch = 16;
        opt.cacheMiB = 512;
        opt.memoryLimit = 5ull << 30;
        struct Scratch {
            int fd = -1;
            ~Scratch() {
                if (fd >= 0)
                    close(fd);
            }
        } scratch;
        for (int i = 4; i < argc; i++) {
            std::string flag = argv[i];
            if (flag == "reference")
                opt.reference = true;
            else if (flag == "disk") {
#ifdef _WIN32
                opt.kvFd = 0; // Windows KvStore creates its own delete-on-close file.
#else
                char name[] = "/data/local/tmp/stella-q4-kv-XXXXXX";
                scratch.fd = mkstemp(name);
                stella::check(scratch.fd >= 0 && unlink(name) == 0,
                              "Cannot create anonymous Qwen4 scratch");
                opt.kvFd = scratch.fd;
#endif
            } else if (flag.starts_with("context="))
                opt.context = std::stoi(flag.substr(8));
            else if (flag.starts_with("cache="))
                opt.cacheMiB = std::stoi(flag.substr(6));
            else
                stella::check(false, "Unknown probe option");
        }
        stella::q4::TextEngine model(fd, opt);
        close(fd);
        auto storage = [&](const std::string &label) {
            // Diagnostic only: make nonempty file-backed I/O observable before
            // reset, rather than relying solely on dirty page-cache accounting.
            auto s = model.storageStats();
            long long bytes = 0, blocks = 0;
#ifndef _WIN32
            struct stat st{};
            if (scratch.fd >= 0) {
                stella::check(fsync(scratch.fd) == 0, "Cannot flush diagnostic KV file");
                fstat(scratch.fd, &st);
                bytes = st.st_size;
                blocks = st.st_blocks;
            }
#endif
            printf("STORAGE step=%s disk=%d capacity=%llu allocated=%llu read_bytes=%llu "
                   "written_bytes=%llu reads=%llu writes=%llu file_size=%lld blocks=%lld\n",
                   label.c_str(), s.disk, (unsigned long long)s.capacity,
                   (unsigned long long)s.allocated, (unsigned long long)s.readBytes,
                   (unsigned long long)s.writtenBytes, (unsigned long long)s.reads,
                   (unsigned long long)s.writes, bytes, blocks);
        };
        storage("open");
        std::string output = argc > 3 && std::string(argv[3]) != "-" ? argv[3] : "";
        int serial = 0;
        std::string step = "single";
        bool capture = true;
        if (!output.empty())
            model.setTrace([&](std::string_view label, int layer, const float *data, size_t count) {
                if (!capture || (step == "aftercancel" && label != "result_output") ||
                    (layer > 3 && label != "result_output" && label != "l_last"))
                    return;
                std::string path = output + "/" + step + "_" + std::to_string(serial++) + "_" +
                                   std::string(label) + "_" + std::to_string(layer) + ".f32";
                FILE *f = fopen(path.c_str(), "wb");
                stella::check(f, "Cannot write diagnostic output");
                stella::check(fwrite(data, sizeof(float), count, f) == count,
                              "Diagnostic write failed");
                fclose(f);
                printf("TRACE %s %zu\n", path.c_str(), count);
            });
        std::vector<std::string> lines;
        if (argv[2][0] == '@') {
            std::ifstream f(argv[2] + 1);
            stella::check(bool(f), "Cannot open token fixture");
            std::string line;
            while (std::getline(f, line))
                if (!line.empty())
                    lines.push_back(line);
        } else
            lines.push_back(std::string("single\t") + argv[2]);
        for (auto &line : lines) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (line == "reset") {
                model.clear();
                storage("reset");
                continue;
            }
            auto sep = line.find('\t');
            stella::check(sep != line.npos, "Invalid token fixture");
            step = line.substr(0, sep);
            serial = 0;
            capture = step != "prefill" && step != "cancel";
            std::stringstream ss(line.substr(sep + 1));
            std::string value;
            std::vector<int> tokens;
            while (std::getline(ss, value, ','))
                tokens.push_back(std::stoi(value));
            if (step == "cancel") {
                model.cancel = false;
                uint64_t allocatedBefore = 0;
                auto u = model.generate(tokens, 32, 0, 711,
                                        [&](std::string_view, int, const stella::Usage &status) {
                                            if (status.generated >= 1) {
                                                allocatedBefore = model.storageStats().allocated;
                                                model.cancel = true;
                                            }
                                        });
                stella::check(u.cancelled, "Cancellation fixture did not cancel");
                stella::check(model.storageStats().allocated == 0 && u.kvStorageBytes == 0,
                              "Cancelled Qwen4 scratch was not reclaimed");
                printf("CANCEL generated=%d allocated_before=%llu reclaimed=1\n", u.generated,
                       (unsigned long long)allocatedBefore);
                storage(step);
                model.cancel = false;
                continue;
            }
            auto start = std::chrono::steady_clock::now();
            const stella::Floats *last = nullptr;
            for (size_t at = 0; at < tokens.size(); at += opt.batch)
                last = &model.evaluate(
                    std::span(tokens).subspan(at, std::min<size_t>(opt.batch, tokens.size() - at)),
                    at + opt.batch >= tokens.size());
            stella::check(last, "Empty token fixture");
            auto &logits = *last;
            auto top = std::max_element(logits.begin(), logits.end());
            printf(
                "RESULT step=%s token=%td logit=%.9g ms=%.1f backend=%s\n", step.c_str(),
                top - logits.begin(), *top,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count(),
                model.backend().c_str());
            storage(step);
        }
#ifndef _WIN32
        if (scratch.fd >= 0)
            stella::check(fsync(scratch.fd) == 0, "Cannot flush diagnostic KV file");
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        printf("RSS_KIB %ld\n", ru.ru_maxrss);
#endif
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
