#include "run.hpp"
#include <iostream>
using namespace ink;
template <class F> double measure(int n, F f) {
    f();
    auto start = Clock::now();
    while (n-- > 0)
        f();
    return elapsed(start);
}
int main() {
    auto r = load("example/alice.ink");
    for (int tokens : {40, 96})
        for (bool cached : {false, true}) {
            IDs output;
            double sec = measure(
                60, [&] { output = generate(r.model, {65, 108}, tokens, .75, 30, {42}, cached); });
            std::cout << "decode cached=" << cached << " generated=" << tokens
                      << " tokens_s=" << 60 * tokens / sec << "\n";
        }
    auto text = read_file("data/alice.txt", 1 << 20);
    while (text.size() < 1048576)
        text += text;
    text.resize(1048576);
    for (int vocab : {512, 1024}) {
        BPE tokenizer;
        tokenizer.fit(text.substr(0, 135452), vocab);
        IDs slow, fast;
        double s = measure(3, [&] {
            slow = BPE::bytes(text);
            int i = 256;
            for (auto [a, b] : tokenizer.merges)
                BPE::replace(slow, a, b, i++);
        });
        double f = measure(3, [&] { fast = tokenizer.ranked(text); });
        require(fast == slow, "encoder mismatch");
        std::cout << "encode vocab=" << vocab << " 1MiB repeated_ms=" << 1000 * s / 3
                  << " queue_ms=" << 1000 * f / 3 << "\n";
    }
    // Estimate operator costs using the actual training shapes.
    for (auto dims : std::vector<IDs>{{64, 2, 4}, {320, 8, 8}}) {
        int d = dims[0], l = dims[1], h = dims[2], m = 192, n = 20;
        Model a({512, 48, d, h, l, 4});
        for (auto &p : a.params)
            p.x->grad.assign(p.x->data.size(), .001);
        auto x = tensor(m, d), qkv = tensor(m, d * 3);
        Random rng{42};
        for (auto v : {x, qkv})
            for (auto &item : v->data)
                item = rng.uniform() - .5;
        parallel = true;
        auto op = [&](auto fn) {
            Tensor y;
            Vec samples;
            for (int repeat = 0; repeat < 5; repeat++)
                samples.push_back(1000 * measure(n, [&] { y = fn(); }) / n);
            std::sort(samples.begin(), samples.end());
            return samples[2];
        };
        auto &b = a.blocks.front();
        std::cout << "width=" << d << " forward_op_ms qkv=" << op([&] { return matmul(x, b.qkv); })
                  << " attention=" << op([&] { return attention(qkv, 48, h); })
                  << " norm=" << op([&] { return norm(x, b.s1, b.b1); })
                  << " ffn=" << op([&] { return matmul(gelu(matmul(x, b.up)), b.down); })
                  << " adamw_all_ms=" << 1000 * measure(n, [&] { a.update(1); }) / n << "\n";
    }
}
