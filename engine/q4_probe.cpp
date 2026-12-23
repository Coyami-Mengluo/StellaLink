#include "q4_engine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/resource.h>
#include <unistd.h>
int main(int argc, char **argv) {
    try {
        stella::check(argc >= 2, "model.gguf [comma separated tokens] [output-prefix]");
        int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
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
        opt.reference = argc > 4 && std::string(argv[4]) == "reference";
        stella::q4::TextEngine model(fd, opt);
        close(fd);
        std::string output = argc > 3 ? argv[3] : "";
        int serial = 0;
        std::string step = "single";
        bool capture = true;
        if (!output.empty())
            model.setTrace([&](std::string_view label, int layer, const float *data, size_t count) {
                if (!capture || (layer > 3 && label != "result_output" && label != "l_last"))
                    return;
                std::string path = output + "/" + step + "_" + std::to_string(serial++) + "_" +
                                   std::string(label) + "_" + std::to_string(layer) + ".f32";
                FILE *f = fopen(path.c_str(), "wb");
                stella::check(f, "Cannot write diagnostic output");
                stella::check(fwrite(data, sizeof(float), count, f) == count, "Diagnostic write failed");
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
                continue;
            }
            auto sep = line.find('\t');
            stella::check(sep != line.npos, "Invalid token fixture");
            step = line.substr(0, sep);
            serial = 0;
            capture = step != "prefill";
            std::stringstream ss(line.substr(sep + 1));
            std::string value;
            std::vector<int> tokens;
            while (std::getline(ss, value, ','))
                tokens.push_back(std::stoi(value));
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
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                model.backend().c_str());
        }
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        printf("RSS_KIB %ld\n", ru.ru_maxrss);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
