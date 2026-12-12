#pragma once
#include "model.hpp"
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/file.h>
#include <unistd.h>

namespace ink {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
inline std::string read_file(const fs::path &file, size_t cap) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    require(bool(in), "cannot open " + file.string());
    auto n = in.tellg();
    require(n > 0 && uint64_t(n) <= cap, "empty or oversized file");
    std::string s(size_t(n), '\0');
    in.seekg(0);
    in.read(s.data(), n);
    require(bool(in), "incomplete read");
    return s;
}
inline uint64_t hash_bytes(std::string_view s) {
    uint64_t v = 14695981039346656037ULL;
    for (unsigned char ch : s)
        v = (v ^ ch) * 1099511628211ULL;
    return v;
}
struct Data {
    IDs train, val;
    uint64_t hash;
    Data(const std::string &text, BPE &bpe, Config &cfg, bool fit) : hash(hash_bytes(text)) {
        size_t split = text.size() * 9 / 10;
        while (split && (text[split] & 0xc0) == 0x80)
            --split;
        std::string_view all = text;
        auto prefix = all.substr(0, split);
        if (fit) {
            // Bound repeated counting to a fixed training-only sample.
            size_t used = std::min<size_t>(prefix.size(), 256 * 1024);
            auto sample = bpe.fit(prefix.substr(0, used), cfg.vocab);
            if (used == prefix.size())
                train = std::move(sample);
        }
        auto encode = [&](std::string_view bytes, IDs &out) {
            constexpr size_t chunk = 1 << 20;
            out.reserve(bytes.size() / 2);
            while (!bytes.empty()) {
                // Fixed byte boundaries keep the priority queue bounded. Preserve v1
                // corpus semantics by only enabling chunking for the new data format.
                auto part = bytes.substr(0, cfg.chunked ? chunk : bytes.size());
                auto ids = bpe.encode(part);
                out.insert(out.end(), ids.begin(), ids.end());
                bytes.remove_prefix(part.size());
            }
        };
        if (train.empty())
            encode(prefix, train);
        encode(all.substr(split), val);
        cfg.vocab = bpe.size();
        require(int(train.size()) > cfg.context && int(val.size()) > cfg.context,
                "corpus too short for train/validation split");
    }
};
struct Batch {
    IDs x, y;
};
inline Batch batch_at(const IDs &ids, int t, int count, Random *rng = nullptr, int start = 0) {
    require(t > 0 && count > 0 && ids.size() > size_t(t) && start >= 0 &&
                (rng || size_t(start) + size_t(count) * t < ids.size()),
            "invalid batch window");
    Batch batch;
    for (int i = 0; i < count; i++) {
        size_t off = rng ? rng->next() % (ids.size() - t) : start + i * t;
        batch.x.insert(batch.x.end(), ids.begin() + off, ids.begin() + off + t);
        batch.y.insert(batch.y.end(), ids.begin() + off + 1, ids.begin() + off + t + 1);
    }
    return batch;
}
inline float evaluate(const Model &model, const IDs &ids, int cap = 2048) {
    NoGrad guard;
    int t = model.c.context, n = std::min(int(ids.size()) - 1, cap) / t;
    require(n > 0, "no evaluation windows");
    double sum = 0;
    for (int i = 0; i < n; i += model.c.batch) {
        int b = std::min(model.c.batch, n - i);
        auto batch = batch_at(ids, t, b, nullptr, i * t);
        sum += b * cross_entropy(model.forward(batch.x, t), batch.y)->data[0];
    }
    return sum / n;
}
struct Metrics {
    int step;
    float train, val, tps, grad;
    float rms = 0, rate = 0, forward_ms = 0, backward_ms = 0, update_ms = 0, peak_mb = 0;
};
struct Timing {
    double forward = 0, backward = 0, update = 0;
};
struct Run {
    BPE bpe;
    Model model;
    Random rng;
    uint64_t hash;
    int step = 0;
    std::vector<Metrics> history;
    Run(Config c, BPE tokenizer, uint64_t seed, uint64_t hash)
        : bpe(std::move(tokenizer)), model(c, seed), rng{seed}, hash(hash) {
        require(bpe.size() == c.vocab, "vocabulary mismatch");
    }
    float grad = 0, rms = 0;
    float train_step(const IDs &ids, Timing *profile = nullptr) {
        auto &c = model.c;
        double total = 0;
        for (int micro = 0; micro < c.accum; micro++) {
            auto batch = batch_at(ids, c.context, c.batch, &rng);
            auto start = Clock::now();
            auto loss = cross_entropy(model.forward(batch.x, c.context, -1, nullptr, nullptr, &rms),
                                      batch.y);
            total += loss->data[0];
            if (profile)
                profile->forward += elapsed(start);
            start = Clock::now();
            backward(loss, 1.f / c.accum, micro > 0);
            if (profile)
                profile->backward += elapsed(start);
        }
        auto start = Clock::now();
        grad = model.update(++step);
        if (profile)
            profile->update += elapsed(start);
        return total / c.accum;
    }
};

// Fixed-width native little-endian format. Serialize fields individually to avoid padding.
struct Archive {
    std::string buf;
    size_t offset = 0;
    bool reading, legacy = false;
    explicit Archive(bool read) : reading(read) {}
    void bytes(void *ptr, size_t n) {
        if (reading) {
            require(n <= buf.size() - offset, "truncated checkpoint");
            std::memcpy(ptr, buf.data() + offset, n);
            offset += n;
        } else
            buf.append(static_cast<char *>(ptr), n);
    }
    template <class T> void io(T &v) {
        static_assert(std::is_arithmetic_v<T>);
        bytes(&v, sizeof v);
    }
    void config(Config &c) {
        io(c.vocab);
        io(c.context);
        io(c.width);
        io(c.heads);
        io(c.layers);
        io(c.batch);
        io(c.sgd);
        io(c.lr);
        io(c.decay);
        io(c.clip);
        if (!legacy) {
            io(c.accum);
            io(c.warmup);
            io(c.horizon);
            io(c.tied);
            io(c.chunked);
        } else
            c.chunked = 0;
        c.check();
    }
    void state(Run &run) {
        io(run.step);
        io(run.rng.state);
        io(run.hash);
        require(run.step >= 0 && run.step <= 100000000, "bad step count");
        int n = int(run.history.size());
        io(n);
        require(n >= 0 && n <= 1000000 && n <= run.step + 1, "bad history length");
        run.history.resize(n);
        int last = -1;
        for (auto &r : run.history) {
            io(r.step);
            io(r.train);
            io(r.val);
            io(r.tps);
            io(r.grad);
            if (!legacy) {
                io(r.rms);
                io(r.rate);
                io(r.forward_ms);
                io(r.backward_ms);
                io(r.update_ms);
                io(r.peak_mb);
                require(std::isfinite(r.rms + r.rate + r.forward_ms + r.backward_ms + r.update_ms +
                                      r.peak_mb),
                        "invalid diagnostics");
            } else
                r.rate = run.model.c.lr;
            require(r.step > last && r.step <= run.step &&
                        std::isfinite(r.train + r.val + r.tps + r.grad),
                    "bad metrics");
            last = r.step;
        }
        for (auto &p : run.model.params)
            for (auto v : {&p.x->data, &p.m, &p.v}) {
                bytes(v->data(), v->size() * sizeof(float));
                for (float f : *v)
                    if (!std::isfinite(f) || (v == &p.v && f < 0))
                        throw std::runtime_error("invalid parameter or moment");
            }
    }
};
static_assert(sizeof(int) == 4 && sizeof(float) == 4);
// The lock inode stays in place while successive checkpoints are atomically replaced.
class WriterLock {
    int fd;

  public:
    explicit WriterLock(const fs::path &file) {
        fd = open((file.string() + ".lock").c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
        require(fd >= 0, "cannot open checkpoint lock");
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            close(fd);
            throw std::runtime_error("another writer holds the checkpoint lock");
        }
    }
    WriterLock(const WriterLock &) = delete;
    WriterLock &operator=(const WriterLock &) = delete;
    ~WriterLock() { close(fd); }
};
inline void save(Run &run, const fs::path &file) {
    Archive a(false);
    a.buf.reserve(256 + run.model.count() * 12 + run.bpe.merges.size() * 8 +
                  run.history.size() * 44);
    a.buf = "INKLM002";
    a.config(run.model.c);
    for (auto &[l, r] : run.bpe.merges) {
        a.io(l);
        a.io(r);
    }
    a.state(run);
    auto hash = hash_bytes(a.buf);
    a.io(hash);
    std::string tmp = file.string() + ".tmp.XXXXXX";
    int fd = mkstemp(tmp.data());
    require(fd >= 0, "cannot create temporary checkpoint");
    size_t offset = 0;
    while (offset < a.buf.size()) {
        auto n = write(fd, a.buf.data() + offset, a.buf.size() - offset);
        if (n <= 0)
            break;
        offset += size_t(n);
    }
    if (close(fd) != 0 || offset != a.buf.size() || rename(tmp.c_str(), file.c_str()) != 0) {
        unlink(tmp.c_str());
        throw std::runtime_error("checkpoint write failed");
    }
}
inline Run load(const fs::path &file) {
    Archive a(true);
    a.buf = read_file(file, 1ULL << 30);
    a.legacy = a.buf.compare(0, 8, "INKLM001") == 0;
    require(a.buf.size() >= 16 && (a.legacy || a.buf.compare(0, 8, "INKLM002") == 0),
            "invalid checkpoint version");
    uint64_t sum;
    std::memcpy(&sum, a.buf.data() + a.buf.size() - 8, 8);
    a.buf.resize(a.buf.size() - 8);
    require(hash_bytes(a.buf) == sum, "checkpoint checksum mismatch");
    a.offset = 8;
    Config c;
    a.config(c);
    BPE tok;
    while (tok.size() < c.vocab) {
        int l, r;
        a.io(l);
        a.io(r);
        tok.append(l, r);
    }
    Run run(c, std::move(tok), 0, 0);
    a.state(run);
    require(a.offset == a.buf.size(), "unexpected checkpoint data");
    return run;
}
} // namespace ink
