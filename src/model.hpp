#pragma once
#include "tensor.hpp"
#include <cstdint>
#include <queue>
#include <string_view>
#include <unordered_map>
namespace ink {
struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (next() >> 11) * 0x1.0p-53; }
};

struct BPE {
    std::vector<std::pair<int, int>> merges;
    std::vector<std::string> pieces;
    BPE() {
        for (int i = 0; i < 256; i++)
            pieces.emplace_back(1, char(i));
    }
    int size() const { return int(pieces.size()); }
    void append(int a, int b) {
        require(a >= 0 && b >= 0 && a < size() && b < size() &&
                    pieces[a].size() + pieces[b].size() <= 256,
                "invalid merge");
        pieces.push_back(pieces[a] + pieces[b]);
        merges.emplace_back(a, b);
    }
    static IDs bytes(std::string_view s) {
        IDs ids;
        ids.reserve(s.size());
        for (unsigned char c : s)
            ids.push_back(c);
        return ids;
    }
    static void replace(IDs &ids, int a, int b, int id) {
        size_t dst = 0;
        for (size_t i = 0; i < ids.size(); i++) {
            if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) {
                ids[dst++] = id;
                i++;
            } else
                ids[dst++] = ids[i];
        }
        ids.resize(dst);
    }
    // Process lowest merge rank first, leftmost occurrence first within a rank.
    // Stale edges are invalidated by the changed token IDs, which only increase.
    IDs encode(std::string_view s) const {
        if (merges.size() > 256)
            return ranked(s);
        auto ids = bytes(s);
        for (size_t i = 0; i < merges.size(); i++)
            replace(ids, merges[i].first, merges[i].second, 256 + i);
        return ids;
    }
    IDs ranked(std::string_view s) const {
        auto ids = bytes(s);
        if (s.size() < 2 || merges.empty())
            return ids;
        std::unordered_map<uint32_t, int> rank;
        for (size_t i = 0; i < merges.size(); i++) {
            auto [l, r] = merges[i];
            rank.emplace((l << 16) | r, 256 + i);
        }
        using Edge = std::pair<int, int>;
        std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> pending;
        IDs next(ids.size()), prev(ids.size());
        std::iota(next.begin(), next.end(), 1);
        std::iota(prev.begin(), prev.end(), -1);
        int n = ids.size();
        auto offer = [&](int i) {
            if (i < 0 || next[i] >= n)
                return;
            auto it = rank.find((ids[i] << 16) | ids[next[i]]);
            if (it != rank.end())
                pending.emplace(it->second, i);
        };
        for (int i = 0; i < n; i++)
            offer(i);
        while (!pending.empty()) {
            auto [token, i] = pending.top();
            pending.pop();
            int j = next[i];
            auto [a, b] = merges[token - 256];
            if (ids[i] != a || j >= n || ids[j] != b)
                continue;
            ids[i] = token;
            ids[j] = -1;
            next[i] = next[j];
            if (next[i] < n)
                prev[next[i]] = i;
            offer(prev[i]);
            offer(i);
        }
        ids.erase(std::remove(ids.begin(), ids.end(), -1), ids.end());
        return ids;
    }
    std::string decode(const IDs &ids) const {
        std::string s;
        for (int id : ids)
            s += pieces.at(id);
        return s;
    }
    IDs fit(std::string_view s, int limit) {
        require(merges.empty() && limit >= 256 && limit <= 4096, "invalid BPE fit");
        auto ids = bytes(s);
        while (size() < limit) {
            std::unordered_map<uint32_t, int> counts;
            int best = 1;
            uint32_t key = 0;
            for (size_t i = 1; i < ids.size(); i++) {
                uint32_t pair = (ids[i - 1] << 16) | ids[i];
                int freq = ++counts[pair];
                if (freq > best || (freq == best && pair < key)) {
                    if (pieces[ids[i - 1]].size() + pieces[ids[i]].size() > 256)
                        continue;
                    key = pair;
                    best = freq;
                }
            }
            if (best < 2)
                break;
            int a = key >> 16, b = key & 65535;
            append(a, b);
            replace(ids, a, b, size() - 1);
        }
        return ids;
    }
};
struct Config {
    int vocab = 512, context = 48, width = 64, heads = 4, layers = 2, batch = 4;
    int sgd = 0;
    float lr = .002f, decay = .01f, clip = 1.f;
    int accum = 1, warmup = 0, horizon = 0, tied = 0, chunked = 1;
    float rate(int step) const {
        if (warmup && step <= warmup)
            return lr * step / warmup;
        if (!horizon)
            return lr;
        double progress = double(std::min(step, horizon) - warmup) / (horizon - warmup);
        return lr * (.55 + .45 * std::cos(3.141592653589793 * progress));
    }
    void check() const {
        require((chunked == 0 || chunked == 1) && accum >= 1 && accum <= 64 &&
                    (tied == 0 || tied == 1) && warmup >= 0 && warmup <= 10000000 && horizon >= 0 &&
                    horizon <= 10000000 && (!horizon || horizon > warmup),
                "invalid accumulation, schedule or tying");
        require(vocab >= 256 && vocab <= 4096 && context >= 2 && context <= 256 && width >= 4 &&
                    width <= 512 && heads > 0 && heads <= 32 && width % heads == 0 && layers >= 1 &&
                    layers <= 12 && batch >= 1 && batch <= 64,
                "invalid dimensions or head count");
        require(lr > 0 && lr <= 1 && clip > 0 && clip <= 100 && decay >= 0 && decay <= 1 &&
                    (sgd == 0 || sgd == 1),
                "invalid optimizer settings");
        // Conservative FP32 working-set budget, including gradient and checkpoint copies.
        int64_t params = int64_t(width) * (2 * vocab + context + layers * (12 * width + 16) + 2);
        int64_t activations =
            int64_t(batch) * context * (layers * (80 * width + 2 * heads * context) + 6 * vocab);
        require(4 * (params * 10 + activations) < (int64_t(4) << 30),
                "configuration exceeds 4 GiB working-set budget");
    }
};
struct Param {
    Tensor x;
    Vec m, v;
    bool decay;
};
struct Block {
    Tensor s1, b1, qkv, out, s2, b2, up, down;
};
// Cache is local to one immutable model and one sequence. Absolute positions
// require rebuilding the prefix whenever the context slides.
struct KVCache {
    struct Layer {
        Vec keys, values;
    };
    std::vector<Layer> layers;
    int used = 0;
    void reset() {
        used = 0;
        layers.clear();
    }
    Tensor append(Tensor qkv, int l, const Config &c) {
        int d = c.width, k = d / c.heads, t = qkv->rows;
        require(!recording && used + t <= c.context && (!used || t == 1), "invalid cache append");
        if (!used && !l)
            layers.resize(c.layers);
        auto &kv = layers.at(l);
        kv.keys.resize((used + t) * d);
        kv.values.resize((used + t) * d);
        for (int i = 0; i < t; i++) {
            auto p = qkv->data.data() + 3 * d * i;
            std::copy_n(p + d, d, kv.keys.data() + (used + i) * d);
            std::copy_n(p + 2 * d, d, kv.values.data() + (used + i) * d);
        }
        if (!used)
            return attention(qkv, t, c.heads);
        auto y = tensor(1, d);
        Vec weights(used + 1);
        for (int h = 0; h < d; h += k) {
            for (int j = 0; j <= used; j++) {
                float dot = 0;
                for (int a = 0; a < k; a++)
                    dot += qkv->data[h + a] * kv.keys[j * d + h + a];
                weights[j] = dot * (1 / std::sqrt(float(k)));
            }
            softmax(weights.data(), used + 1);
            for (int j = 0; j <= used; j++)
                for (int a = 0; a < k; a++)
                    y->data[h + a] += weights[j] * kv.values[j * d + h + a];
        }
        return y;
    }
};
struct Model {
    Config c;
    std::vector<Param> params;
    std::vector<Block> blocks;
    Tensor tok, pos, scale, shift, head;
    explicit Model(Config cfg, uint64_t seed = 1) : c(cfg) {
        c.check();
        Random rng{seed};
        auto param = [&](int r, int n, float radius, bool decay = false) {
            auto x = tensor(r, n);
            for (float &v : x->data)
                v = radius < 0 ? 1 : radius * (2 * rng.uniform() - 1);
            params.push_back({x, Vec(x->data.size()), Vec(x->data.size()), decay});
            return x;
        };
        int d = c.width;
        tok = param(c.vocab, d, .05f);
        pos = param(c.context, d, .02f);
        auto matrix = [&](int r, int n, bool residual = false) {
            return param(r, n, std::sqrt(3.f / r / (residual ? 2 * c.layers : 1)), true);
        };
        for (int i = 0; i < c.layers; i++)
            blocks.push_back({param(1, d, -1), param(1, d, 0), matrix(d, 3 * d), matrix(d, d, true),
                              param(1, d, -1), param(1, d, 0), matrix(d, 4 * d),
                              matrix(4 * d, d, true)});
        scale = param(1, d, -1);
        shift = param(1, d, 0);
        head = c.tied ? tok : matrix(d, c.vocab);
    }
    size_t count() const {
        size_t n = 0;
        for (auto &p : params)
            n += p.x->data.size();
        return n;
    }
    Tensor forward(const IDs &ids, int t, int layer = -1, Vec *capture = nullptr,
                   KVCache *cache = nullptr, float *rms = nullptr) const {
        if (cache)
            require(!capture && ids.size() == size_t(t), "cache requires a single sequence");
        require(t > 0 && t <= c.context && !ids.empty() && ids.size() % t == 0 &&
                    ids.size() / t <= size_t(c.batch),
                "invalid input shape");
        IDs indices(ids.size());
        for (size_t i = 0; i < ids.size(); i++)
            indices[i] = i % t + (cache ? cache->used : 0);
        auto x = add(gather(tok, ids), gather(pos, indices));
        for (int l = 0; l < c.layers; l++) {
            auto &b = blocks[l];
            auto qkv = matmul(norm(x, b.s1, b.b1), b.qkv);
            auto a = cache ? cache->append(qkv, l, c)
                           : attention(qkv, t, c.heads, l == layer ? capture : nullptr);
            x = add(x, matmul(a, b.out));
            x = add(x, matmul(gelu(matmul(norm(x, b.s2, b.b2), b.up)), b.down));
        }
        if (cache)
            cache->used += t;
        if (rms) {
            double sum = 0;
            for (float v : x->data)
                sum += double(v) * v;
            *rms = std::sqrt(sum / x->data.size());
        }
        auto normalized = norm(x, scale, shift);
        return c.tied ? project(normalized, tok) : matmul(normalized, head);
    }
    // Global clipping precedes both optimizers. Only projection matrices decay.
    float update(int step) {
        require(step > 0, "optimizer steps start at one");
        float lr = c.rate(step);
        double ss = 0;
        for (auto &p : params) {
            require(p.x->grad.size() == p.x->data.size(), "missing gradient");
            for (float g : p.x->grad)
                ss += double(g) * g;
        }
        require(std::isfinite(ss), "non-finite gradient");
        float length = std::sqrt(ss), factor = length > c.clip ? c.clip / length : 1;
        float u = 1 / (1 - std::pow(.9, step)), v = 1 / (1 - std::pow(.999, step));
        for (auto &p : params) {
            float decay = p.decay ? c.decay : 0;
            for (size_t i = 0; i < p.x->data.size(); i++) {
                float &w = p.x->data[i], g = p.x->grad[i] * factor;
                if (!c.sgd) {
                    p.m[i] = .9f * p.m[i] + .1f * g;
                    p.v[i] = .999f * p.v[i] + .001f * g * g;
                    g = p.m[i] * u / (std::sqrt(p.v[i] * v) + 1e-8f);
                }
                w -= lr * (g + decay * w);
            }
        }
        return length;
    }
};
inline int sample(Vec logits, float temperature, int topk, Random &rng) {
    require(!logits.empty() && temperature >= 0 && temperature <= 10 && topk >= 0,
            "invalid sampler");
    for (float v : logits)
        require(std::isfinite(v), "non-finite logits");
    IDs ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (!temperature)
        return std::max_element(logits.begin(), logits.end()) - logits.begin();
    int k = topk ? std::min(topk, int(ids.size())) : int(ids.size());
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    Vec p(k);
    for (int i = 0; i < k; i++)
        p[i] = (logits[ids[i]] - logits[ids[0]]) / temperature;
    softmax(p.data(), k);
    double r = rng.uniform();
    for (int i = 0; i < k; i++)
        if ((r -= p[i]) < 0)
            return ids[i];
    return ids[k - 1];
}
inline IDs window(const IDs &ids, int t) {
    return IDs(ids.end() - std::min(int(ids.size()), t), ids.end());
}
inline IDs generate(const Model &model, IDs ids, int n, float temp, int k, Random rng,
                    bool cached = true) {
    KVCache cache;
    NoGrad guard;
    require(!ids.empty() && n >= 0 && n <= 4096, "empty prompt or invalid length");
    for (int i = 0; i < n; i++) {
        if (cache.used == model.c.context)
            cache.reset();
        auto ctx = cache.used ? IDs{ids.back()} : window(ids, model.c.context);
        auto logits = model.forward(ctx, int(ctx.size()), -1, nullptr, cached ? &cache : nullptr);
        ids.push_back(
            sample(Vec(logits->data.end() - model.c.vocab, logits->data.end()), temp, k, rng));
    }
    return ids;
}
} // namespace ink
