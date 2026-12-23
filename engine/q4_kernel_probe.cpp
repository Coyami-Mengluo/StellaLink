// Developer-only: same input through batched versus single-token CPU kernels.
#include "math.h"
#include "q4_layout.h"
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
using namespace stella;
int main(int argc, char **argv) {
  try {
    check(argc == 2, "model.gguf");
    int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    check(fd >= 0, "open model");
    q4::Layout w(fd, false);
    close(fd);
    std::vector<std::pair<std::string, Tensor>> tests;
    auto add = [&](std::string name, Tensor t) {
      if (t.data && format(t.type)->fast) {
        t.rows = std::min(t.rows, 128);
        t.planes = 1;
        tests.push_back({name, t});
      }
    };
    for (int i : {0, 1, 3, 16, 39}) {
      auto &b = w.blocks.at(i);
      auto prefix = std::to_string(i) + "/";
      add(prefix + "hc_down", b.att.down);
      add(prefix + "hc_up", b.att.up);
      add(prefix + "shared_gate", b.core.sharedGate);
      add(prefix + "shared_down", b.core.sharedDown);
      add(prefix + "expert_gate", b.core.gate);
      add(prefix + "expert_up", b.core.up);
      add(prefix + "expert_down", b.core.down);
      if (b.core.kvIndex < 0) {
        add(prefix + "qkv", b.core.linear.qkv);
        add(prefix + "ssm_out", b.core.linear.out);
      } else {
        add(prefix + "q", b.core.q);
        add(prefix + "k", b.core.k);
        add(prefix + "out", b.core.out);
        add(prefix + "indexq", b.index.q);
      }
    }
    Math one(4, false, false), bat(4, false, true, BatchKernel::I8mm);
    int checked = 0;
    double worst = 0;
    for (auto &[name, t] : tests)
      for (int batch : {2, 3, 5, 16}) {
        Floats x(size_t(batch) * t.cols), a(size_t(batch) * t.rows),
            b(a.size());
        for (size_t i = 0; i < x.size(); i++)
          x[i] = std::sin(float(i) * .00073f) + std::cos(float(i) * .47892f);
        bat.linear(t, x.data(), b.data(), batch);
        for (int i = 0; i < batch; i++)
          one.linear(t, x.data() + size_t(i) * t.cols,
                     a.data() + size_t(i) * t.rows, 1);
        double diff = 0, norm = 0;
        float max = 0;
        for (size_t i = 0; i < a.size(); i++) {
          double e = a[i] - b[i];
          diff += e * e;
          norm += double(a[i]) * a[i];
          max = std::max(max, std::abs(a[i] - b[i]));
        }
        double rel = std::sqrt(diff / std::max(norm, 1e-30));
        worst = std::max(worst, rel);
        checked++;
        printf("%s type=%u batch=%d rel=%.9g max=%.9g\n", name.c_str(), t.type,
               batch, rel, max);
        check(std::isfinite(rel) && rel < 1e-5,
              "batched kernel differs from per-token");
      }
    printf("PASS %d matrices max_rel=%.9g\n", checked, worst);
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "ERROR %s\n", e.what());
    return 1;
  }
}
