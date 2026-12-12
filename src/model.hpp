#pragma once
#include "tensor.hpp"
#include <cstdint>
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
    static IDs bytes(const std::string &s) {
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
    IDs encode(const std::string &s) const {
        auto ids = bytes(s);
        for (size_t i = 0; i < merges.size(); i++)
            replace(ids, merges[i].first, merges[i].second, 256 + i);
        return ids;
    }
    std::string decode(const IDs &ids) const {
        std::string s;
        for (int id : ids)
            s += pieces.at(id);
        return s;
    }
    IDs fit(const std::string &s, int limit) {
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
    void check() const {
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
        head = matrix(d, c.vocab);
    }
    size_t count() const {
        size_t n = 0;
        for (auto &p : params)
            n += p.x->data.size();
        return n;
    }
    Tensor forward(const IDs &ids, int t, int layer = -1, Vec *capture = nullptr) const {
        require(t > 0 && t <= c.context && !ids.empty() && ids.size() % t == 0 &&
                    ids.size() / t <= size_t(c.batch),
                "invalid input shape");
        IDs indices(ids.size());
        for (size_t i = 0; i < ids.size(); i++)
            indices[i] = i % t;
        auto x = add(gather(tok, ids), gather(pos, indices));
        for (int l = 0; l < c.layers; l++) {
            auto &b = blocks[l];
            auto qkv = matmul(norm(x, b.s1, b.b1), b.qkv);
            auto a = attention(qkv, t, c.heads, l == layer ? capture : nullptr);
            x = add(x, matmul(a, b.out));
            x = add(x, matmul(gelu(matmul(norm(x, b.s2, b.b2), b.up)), b.down));
        }
        return matmul(norm(x, scale, shift), head);
    }
    // Global clipping precedes both optimizers. Only projection matrices decay.
    float update(int step) {
        require(step > 0, "optimizer steps start at one");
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
                w -= c.lr * (g + decay * w);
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
inline IDs generate(const Model &model, IDs ids, int n, float temp, int k, Random rng) {
    NoGrad guard;
    require(!ids.empty() && n >= 0 && n <= 4096, "empty prompt or invalid length");
    for (int i = 0; i < n; i++) {
        auto ctx = window(ids, model.c.context);
        auto logits = model.forward(ctx, int(ctx.size()));
        ids.push_back(
            sample(Vec(logits->data.end() - model.c.vocab, logits->data.end()), temp, k, rng));
    }
    return ids;
}
} // namespace ink
