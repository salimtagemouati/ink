#include "run.hpp"
#include <iostream>
#include <unistd.h>
using namespace ink;
using std::cout;
void near(float a, float b, float tol = 1e-5f) {
    require(std::abs(a - b) <= tol, "expected " + std::to_string(b) + ", got " + std::to_string(a));
}
template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("expected rejection");
}
void tokenizer() {
    BPE b;
    auto ids = b.fit("abababab", 270);
    require(b.size() == 258 && ids == IDs({257, 257}), "overlap and early stop");
    require(b.encode("ababa") == IDs({257, 97}), "merge order");
    std::string all;
    for (int i = 0; i < 256; i++)
        all += char(i);
    all += "Hello! 𝛑 東京\n🌍";
    BPE b2;
    auto many = all + all + all;
    auto train = b2.fit(many, 420);
    require(b2.decode(train) == many && b2.encode(many) == train &&
                b2.decode(b2.encode(all)) == all,
            "byte roundtrip");
    BPE ties;
    ties.fit("cdcdabab", 257);
    require(ties.pieces.back() == "ab", "deterministic ties");
    rejects([&] { b.append(1, b.size()); });
}
void primitives() {
    auto a = tensor(2, 3), b = tensor(3, 2);
    a->data = {1, 2, 3, 4, 5, 6};
    b->data = {1, 2, 3, 4, 5, 6};
    require(matmul(a, b)->data == Vec({22, 28, 49, 64}), "matmul");
    auto logits = tensor(1, 3);
    logits->data = {1000, 1000, -1000};
    auto loss = cross_entropy(logits, {2});
    backward(loss);
    near(loss->data[0], 2000 + std::log(2.f), .001);
    near(logits->grad[2], -1);
    auto w = tensor(1, 1);
    w->data[0] = 3;
    auto z = matmul(w, w);
    auto doubled = add(z, z);
    backward(doubled);
    near(w->grad[0], 12);
    backward(doubled);
    near(w->grad[0], 12);
    {
        NoGrad guard;
        auto v = add(w, w);
        require(!v->pull && v->parents.empty(), "inference graph");
    }
    rejects([&] { backward(logits); });
    rejects([&] { gather(b, {-1}); });
    rejects([&] { matmul(a, a); });
    rejects([&] { cross_entropy(a, {0, 3}); });
    rejects([&] { attention(a, 2, 2); });
    rejects([&] { add(a, b); });
    Config c;
    c.heads = 3;
    rejects([&] { c.check(); });
    c.heads = 32;
    c.width = 512;
    c.layers = 12;
    c.context = 256;
    c.batch = 64;
    rejects([&] { c.check(); });
}
// Perturb each scalar separately. The test uses central differences and checks both
// pointwise mixed tolerances and aggregate relative L2 error (including zero entries).
template <class F>
void gradcheck(std::string name, std::vector<Tensor> inputs, F fn, float eps, float atol) {
    auto loss = fn();
    backward(loss);
    NoGrad guard;
    double diff = 0, mag = 0;
    float worst = 0;
    int n = 0;
    for (auto &x : inputs)
        for (size_t i = 0; i < x->data.size(); i++) {
            float &v = x->data[i], old = v;
            v = old + eps;
            float hi = fn()->data[0];
            v = old - eps;
            float lo = fn()->data[0];
            v = old;
            float numeric = (hi - lo) / (2 * eps), exact = x->grad[i];
            float delta = std::abs(numeric - exact);
            require(delta <= atol + .025f * std::abs(numeric),
                    name + " gradient " + std::to_string(n) + " numeric=" +
                        std::to_string(numeric) + " analytic=" + std::to_string(exact));
            worst = std::max(worst, delta);
            diff += delta * delta;
            mag += numeric * numeric + exact * exact;
            n++;
        }
    double relative = std::sqrt(diff / mag);
    cout << name << " checked=" << n << " max_abs=" << worst << " relative_l2=" << relative << "\n";
    require(relative < .005, name + " relative error too high");
}
void gradients() {
    Random rng{11};
    auto randmat = [&](int r, int c) {
        auto x = tensor(r, c);
        for (auto &v : x->data)
            v = 2 * rng.uniform() - 1;
        return x;
    };
    auto x = randmat(4, 3), w = randmat(3, 5), b = randmat(1, 5), s = randmat(1, 5),
         bias = randmat(1, 5);
    gradcheck(
        "ops", {x, w, b, s, bias},
        [&] {
            auto proj = add(matmul(gather(x, {2, 0, 2, 3}), w), b);
            return cross_entropy(gelu(norm(proj, s, bias)), {1, 4, 2, 3});
        },
        .002, .00015);
    auto q = randmat(6, 12);
    gradcheck(
        "attention", {q}, [&] { return cross_entropy(attention(q, 3, 2), {0, 1, 2, 2, 3, 0}); },
        .002, .00015);
    Config c{256, 3, 4, 2, 1, 1};
    Model m(c, 87);
    // Move embeddings away from zero to condition the finite differences through LayerNorm.
    for (auto a : {m.tok, m.pos})
        for (auto &v : a->data)
            v *= 15;
    std::vector<Tensor> leaves;
    for (auto &p : m.params)
        leaves.push_back(p.x);
    gradcheck(
        "decoder", leaves, [&] { return cross_entropy(m.forward({2, 4, 2}, 3), {4, 2, 5}); }, .002,
        .0006);
}
void masking() {
    Model m({256, 5, 8, 2, 2, 2}, 33);
    Vec p;
    auto a = m.forward({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 5, 1, &p);
    auto b = m.forward({1, 2, 3, 7, 8, 1, 2, 3, 4, 5}, 5);
    for (int i = 0; i < 256 * 3; i++)
        near(a->data[i], b->data[i]);
    for (int i = 0; i < 256 * 5; i++)
        near(a->data[i], b->data[1280 + i]);
    for (int i = 0; i < 20; i++) {
        float sum = 0;
        for (int j = 0; j < 5; j++) {
            sum += p[i * 5 + j];
            if (j > i % 5)
                near(p[i * 5 + j], 0);
        }
        near(sum, 1);
    }
}
void optimizers() {
    for (int sgd : {0, 1}) {
        Config c{256, 3, 4, 2, 1, 1, sgd, .1f, .1f, 1.f};
        Model m(c);
        for (auto &p : m.params)
            p.x->grad.resize(p.x->data.size());
        m.head->data[0] = 2;
        m.head->grad[0] = 3;
        m.tok->grad[0] = 4;
        float v = m.tok->data[0];
        near(m.update(1), 5);
        near(m.head->data[0], sgd ? 1.92f : 1.88f);
        near(m.tok->data[0], v - (sgd ? .08f : .1f));
    }
    Random rng{1};
    require(sample({1, 3, 2}, 0, 0, rng) == 1, "greedy");
    int hits = 0;
    for (int i = 0; i < 1000; i++) {
        int j = sample({1, 2, 3}, 1, 2, rng);
        require(j != 0, "top-k");
        hits += j == 2;
    }
    require(hits > 680 && hits < 780, "sampling distribution");
    rejects([&] { sample({1, 2}, -1, 0, rng); });
}
void checkpoint() {
    Config c{258, 8, 16, 2, 1, 2, 0, .01f};
    BPE b;
    b.fit("abababab", 258);
    Run r(c, b, 33, 111);
    IDs ids;
    for (int i = 0; i < 200; i++)
        ids.push_back(i % 4);
    float before = evaluate(r.model, ids);
    for (int i = 0; i < 35; i++)
        r.train_step(ids);
    require(evaluate(r.model, ids) < .15f * before, "failed to overfit");
    auto file = fs::temp_directory_path() / ("ink-test-" + std::to_string(getpid()));
    save(r, file);
    auto copy = load(file);
    require(copy.bpe.pieces == r.bpe.pieces, "saved tokenizer");
    for (int i = 0; i < 5; i++)
        near(r.train_step(ids), copy.train_step(ids), 0);
    for (size_t i = 0; i < r.model.params.size(); i++) {
        auto &a = r.model.params[i], &b = copy.model.params[i];
        require(a.x->data == b.x->data && a.m == b.m && a.v == b.v, "resume mismatch");
    }
    std::ofstream(file, std::ios::app) << "?";
    rejects([&] { load(file); });
    fs::resize_file(file, 12);
    rejects([&] { load(file); });
    fs::remove(file);
    cout << "overfit " << before << " -> " << evaluate(r.model, ids) << "\n";
}
void parity() {
    Config c{256, 7, 12, 3, 1, 2};
    IDs x;
    for (int i = 0; i < 14; i++)
        x.push_back(i);
    Model ref(c, 1);
    backend = Backend::portable;
    auto expected = cross_entropy(ref.forward(x, 7), x);
    backward(expected);
    for (auto b : {Backend::portable, Backend::neon, Backend::blas}) {
        backend = b;
        parallel = true;
        Model m(c, 1);
        auto loss = cross_entropy(m.forward(x, 7), x);
        backward(loss);
        near(loss->data[0], expected->data[0]);
        for (size_t i = 0; i < m.params.size(); i++) {
            auto &g = m.params[i].x->grad;
            for (size_t j = 0; j < g.size(); j++)
                near(g[j], ref.params[i].x->grad[j], .0001);
        }
    }
    parallel = false;
}
int main() try {
    tokenizer();
    primitives();
    gradients();
    masking();
    optimizers();
    checkpoint();
    parity();
    cout << "all C++ tests passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
