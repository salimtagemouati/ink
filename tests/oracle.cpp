// Binary fixture for independent verification. No Python dependency in the engine.
#include "model.hpp"
#include <iostream>
using namespace ink;
void dump(const Vec &v) {
    std::cout.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float));
}
int main(int argc, char **argv) {
    Config cfg{256, 33, 16, 4, 2, 2};
    cfg.sgd = argc > 1 && std::string(argv[1]) == "sgd";
    cfg.clip = .25f;
    parallel = true;
    Model model(cfg, 87);
    for (auto &p : model.params)
        dump(p.x->data);
    for (int step = 1; step <= 3; step++) {
        IDs x, y;
        for (int i = 0; i < 66; i++) {
            x.push_back((i * i + step * 7) % 103);
            y.push_back((i * 31 + step) % 256);
        }
        Vec attention;
        auto logits = model.forward(x, 33, 1, &attention);
        auto loss = cross_entropy(logits, y);
        backward(loss);
        dump(logits->data);
        dump(attention);
        dump(loss->data);
        for (auto &p : model.params)
            dump(p.x->grad);
        dump({model.update(step)});
        for (auto &p : model.params)
            dump(p.x->data);
    }
}
