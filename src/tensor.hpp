#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace ink {
using Vec = std::vector<float>;
using IDs = std::vector<int>;
inline void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
enum class Backend { portable, neon, blas };
#ifdef __APPLE__
inline Backend backend = Backend::blas;
#else
inline Backend backend = Backend::portable;
#endif
inline bool parallel = false;

// Row-major C += op(A) op(B). All paths support transposes for reverse mode.
inline void gemm(const float *a, const float *b, float *c, int m, int k, int n, bool ta = false,
                 bool tb = false) {
#ifdef __APPLE__
    if (backend == Backend::blas) {
        cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                    m, n, k, 1, a, ta ? m : k, b, tb ? k : n, 1, c, n);
        return;
    }
#endif
    for (int i = 0; i < m; i++) {
        if (tb) {
            for (int j = 0; j < n; j++) {
                float s = 0;
                for (int p = 0; p < k; p++)
                    s += a[ta ? p * m + i : i * k + p] * b[j * k + p];
                c[i * n + j] += s;
            }
        } else
            for (int p = 0; p < k; p++) {
                float v = a[ta ? p * m + i : i * k + p];
                int j = 0;
#ifdef __aarch64__
                if (backend == Backend::neon)
                    for (; j + 4 <= n; j += 4) {
                        float *dst = c + i * n + j;
                        vst1q_f32(dst, vfmaq_n_f32(vld1q_f32(dst), vld1q_f32(b + p * n + j), v));
                    }
#endif
                for (; j < n; j++)
                    c[i * n + j] += v * b[p * n + j];
            }
    }
}

struct Node;
using Tensor = std::shared_ptr<Node>;
using Pullback = std::function<void(const Vec &)>;
inline thread_local bool recording = true;
struct NoGrad {
    bool previous = recording;
    NoGrad() { recording = false; }
    ~NoGrad() { recording = previous; }
};
struct Node {
    int rows, cols;
    Vec data, grad;
    std::vector<Tensor> parents;
    Pullback pull;
    Node(int r, int c) : rows(r), cols(c) {
        require(r > 0 && c > 0 && int64_t(r) * c <= 100000000, "invalid tensor size");
        data.resize(size_t(r) * c);
    }
    void track(std::vector<Tensor> inputs, Pullback f) {
        if (recording) {
            parents = std::move(inputs);
            pull = std::move(f);
        }
    }
};
inline Tensor tensor(int r, int c) {
    return std::make_shared<Node>(r, c);
}

// One fresh gradient per reachable node. Shared leaves receive the sum over every edge.
inline void backward(const Tensor &loss, float seed = 1, bool accumulate = false) {
    require(loss->data.size() == 1, "backward expects a scalar");
    std::vector<Tensor> topo;
    std::unordered_set<Node *> seen;
    auto visit = [&](auto &self, const Tensor &x) -> void {
        if (!seen.insert(x.get()).second)
            return;
        for (auto &p : x->parents)
            self(self, p);
        if (!accumulate || x->pull || x->grad.empty())
            x->grad.assign(x->data.size(), 0);
        topo.push_back(x);
    };
    visit(visit, loss);
    loss->grad[0] = seed;
    for (auto it = topo.rbegin(); it != topo.rend(); ++it)
        if ((*it)->pull)
            (*it)->pull((*it)->grad);
}
inline Tensor matmul(Tensor x, Tensor w) {
    int m = x->rows, k = x->cols, n = w->cols;
    require(k == w->rows, "matmul shape mismatch");
    auto y = tensor(m, n);
    gemm(x->data.data(), w->data.data(), y->data.data(), m, k, n);
    y->track({x, w}, [=](const Vec &g) {
        gemm(g.data(), w->data.data(), x->grad.data(), m, n, k, false, true);
        gemm(x->data.data(), g.data(), w->grad.data(), k, m, n, true, false);
    });
    return y;
}
// Output projection with the embedding table as a shared, transposed weight.
inline Tensor project(Tensor x, Tensor w) {
    int m = x->rows, k = x->cols, n = w->rows;
    require(k == w->cols, "projection shape mismatch");
    auto y = tensor(m, n);
    gemm(x->data.data(), w->data.data(), y->data.data(), m, k, n, false, true);
    y->track({x, w}, [=](const Vec &g) {
        gemm(g.data(), w->data.data(), x->grad.data(), m, n, k);
        gemm(g.data(), x->data.data(), w->grad.data(), n, m, k, true, false);
    });
    return y;
}
inline Tensor add(Tensor x, Tensor b) {
    require(x->cols == b->cols && (x->rows == b->rows || b->rows == 1), "add shape mismatch");
    auto y = tensor(x->rows, x->cols);
    auto n = b->data.size();
    for (size_t i = 0; i < x->data.size(); i++)
        y->data[i] = x->data[i] + b->data[i % n];
    y->track({x, b}, [=](const Vec &g) {
        for (size_t i = 0; i < g.size(); i++) {
            x->grad[i] += g[i];
            b->grad[i % n] += g[i];
        }
    });
    return y;
}
inline Tensor gather(Tensor w, const IDs &ids) {
    int d = w->cols;
    auto y = tensor(int(ids.size()), d);
    for (int i = 0; i < y->rows; i++) {
        require(ids[i] >= 0 && ids[i] < w->rows, "bad embedding index");
        std::copy_n(&w->data[ids[i] * d], d, &y->data[i * d]);
    }
    y->track({w}, [=](const Vec &g) {
        for (size_t i = 0; i < ids.size(); i++)
            for (int j = 0; j < d; j++)
                w->grad[ids[i] * d + j] += g[i * d + j];
    });
    return y;
}
inline Tensor gelu(Tensor x) {
    auto y = tensor(x->rows, x->cols);
    Vec derivative(recording ? x->data.size() : 0);
    constexpr float a = 0.7978845608f, b = 0.044715f;
    for (size_t i = 0; i < x->data.size(); i++) {
        float v = x->data[i];
        y->data[i] = a * v * (1 + b * v * v);
    }
#ifdef __APPLE__
    if (backend == Backend::blas) {
        int n = int(x->data.size());
        vvtanhf(y->data.data(), y->data.data(), &n);
    } else
#endif
        for (auto &v : y->data)
            v = std::tanh(v);
    for (size_t i = 0; i < x->data.size(); i++) {
        float v = x->data[i], t = y->data[i];
        y->data[i] = .5f * v * (1 + t);
        if (recording)
            derivative[i] = .5f * (1 + t + v * (1 - t * t) * a * (1 + 3 * b * v * v));
    }
    y->track({x}, [x, d = std::move(derivative)](const Vec &g) {
        for (size_t i = 0; i < g.size(); i++)
            x->grad[i] += d[i] * g[i];
    });
    return y;
}
inline Tensor norm(Tensor x, Tensor scale, Tensor shift) {
    int d = x->cols;
    require(scale->rows == 1 && shift->rows == 1 && scale->cols == d && shift->cols == d,
            "norm shape mismatch");
    auto y = tensor(x->rows, d);
    Vec inv(x->rows), z(x->data.size());
    for (int r = 0; r < x->rows; r++) {
        auto p = &x->data[r * d];
        float mean = std::accumulate(p, p + d, 0.0) / d;
        double var = 0;
        for (int j = 0; j < d; j++)
            var += (p[j] - mean) * (p[j] - mean);
        inv[r] = 1 / std::sqrt(var / d + 1e-5);
        for (int j = 0; j < d; j++) {
            int i = r * d + j;
            z[i] = (p[j] - mean) * inv[r];
            y->data[i] = scale->data[j] * z[i] + shift->data[j];
        }
    }
    y->track({x, scale, shift}, [=, z = std::move(z)](const Vec &g) {
        for (int r = 0; r < x->rows; r++) {
            float sum = 0, dot = 0;
            for (int j = 0; j < d; j++) {
                int i = r * d + j;
                float v = g[i] * scale->data[j];
                sum += v;
                dot += v * z[i];
                scale->grad[j] += g[i] * z[i];
                shift->grad[j] += g[i];
            }
            for (int j = 0; j < d; j++) {
                int i = r * d + j;
                x->grad[i] += inv[r] * (g[i] * scale->data[j] - (sum + dot * z[i]) / d);
            }
        }
    });
    return y;
}
inline float softmax(float *p, int n) {
    float mx = *std::max_element(p, p + n), s = 0;
#ifdef __APPLE__
    if (backend == Backend::blas && n >= 32) {
        for (int j = 0; j < n; j++)
            p[j] -= mx;
        vvexpf(p, p, &n);
        s = std::accumulate(p, p + n, 0.f);
    } else
#endif
        for (int j = 0; j < n; j++) {
            p[j] = std::exp(p[j] - mx);
            s += p[j];
        }
    for (int j = 0; j < n; j++)
        p[j] /= s;
    return std::log(s);
}
inline Tensor cross_entropy(Tensor logits, const IDs &target) {
    int d = logits->cols, m = logits->rows;
    require(int(target.size()) == m, "target count mismatch");
    auto y = tensor(1, 1);
    Vec p = logits->data;
    double total = 0;
    for (int r = 0; r < m; r++) {
        require(target[r] >= 0 && target[r] < d, "target out of bounds");
        auto row = &p[r * d];
        float gap = *std::max_element(row, row + d) - row[target[r]];
        total += gap + softmax(row, d);
        row[target[r]] -= 1;
    }
    y->data[0] = total / m;
    y->track({logits}, [logits, m, p = std::move(p)](const Vec &g) {
        for (size_t i = 0; i < p.size(); i++)
            logits->grad[i] += g[0] * p[i] / m;
    });
    return y;
}
template <typename F> void for_heads(int count, F fn) {
#ifdef __APPLE__
    if (parallel && count > 1) {
        dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn,
                         [](void *p, size_t i) { (*static_cast<F *>(p))(int(i)); });
        return;
    }
#endif
    for (int i = 0; i < count; i++)
        fn(i);
}

// Each job owns a disjoint (batch, head) slice in Q, K, V and their gradients.
// Packed input [B*T, 3*D], probability cache [B,H,T,T], output [B*T,D].
inline Tensor attention(Tensor qkv, int t, int heads, Vec *capture = nullptr) {
    int d = qkv->cols / 3;
    require(t > 0 && heads > 0 && qkv->rows % t == 0 && qkv->cols % 3 == 0 && d % heads == 0,
            "invalid attention dimensions");
    int k = d / heads, stride = 3 * d, jobs = qkv->rows / t * heads;
    require(int64_t(jobs) * t * t <= 100000000, "attention too large");
    float scale = 1 / std::sqrt(float(k));
    auto y = tensor(qkv->rows, d);
    Vec prob(jobs * t * t);
    for_heads(jobs, [&](int h) {
        int start = h / heads * t, off = h % heads * k;
        auto q = &qkv->data[start * stride + off];
        auto out = &y->data[start * d + off];
        for (int i = 0; i < t; i++) {
            auto p = &prob[(h * t + i) * t];
            for (int j = 0; j <= i; j++) {
                float dot = 0;
                for (int a = 0; a < k; a++)
                    dot += q[i * stride + a] * q[j * stride + d + a];
                p[j] = dot * scale;
            }
            softmax(p, i + 1);
            for (int j = 0; j <= i; j++)
                for (int a = 0; a < k; a++)
                    out[i * d + a] += p[j] * q[j * stride + 2 * d + a];
        }
    });
    if (capture)
        *capture = prob;
    y->track({qkv}, [=, prob = std::move(prob)](const Vec &g) {
        for_heads(jobs, [&](int h) {
            int start = h / heads * t, off = h % heads * k;
            auto q = &qkv->data[start * stride + off], dq = &qkv->grad[start * stride + off];
            auto dy = &g[start * d + off];
            Vec dp(t);
            for (int i = 0; i < t; i++) {
                auto p = &prob[(h * t + i) * t];
                float sum = 0;
                for (int j = 0; j <= i; j++) {
                    float dot = 0;
                    for (int a = 0; a < k; a++) {
                        dot += dy[i * d + a] * q[j * stride + 2 * d + a];
                        dq[j * stride + 2 * d + a] += p[j] * dy[i * d + a];
                    }
                    dp[j] = dot;
                    sum += dot * p[j];
                }
                // Jacobian-vector product for the row softmax, including the score scale.
                for (int j = 0; j <= i; j++) {
                    float ds = p[j] * (dp[j] - sum) * scale;
                    for (int a = 0; a < k; a++) {
                        dq[i * stride + a] += ds * q[j * stride + d + a];
                        dq[j * stride + d + a] += ds * q[i * stride + a];
                    }
                }
            }
        });
    });
    return y;
}
} // namespace ink
