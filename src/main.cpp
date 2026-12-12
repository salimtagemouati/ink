#include "run.hpp"
#include <csignal>
#include <iostream>
#include <map>
static volatile std::sig_atomic_t stopping = 0;
#include <sys/resource.h>

using namespace ink;
using std::cout;
struct Args {
    std::map<std::string, std::string> args;
    Args(int argc, char **argv) {
        for (int i = 2; i < argc; i += 2) {
            std::string key = argv[i];
            require(key.starts_with("--") && i + 1 < argc && !args.count(key),
                    "expected unique --option value pairs");
            args[key] = argv[i + 1];
        }
    }
    std::string get(std::string key, std::string def) {
        auto it = args.find(key);
        if (it == args.end())
            return def;
        auto v = it->second;
        args.erase(it);
        return v;
    }
    int number(std::string key, int def) {
        auto s = get(key, std::to_string(def));
        size_t end;
        int n = std::stoi(s, &end);
        require(end == s.size(), "invalid " + key);
        return n;
    }
    float real(std::string key, float def) {
        auto s = get(key, "");
        if (s.empty())
            return def;
        size_t end;
        float x = std::stof(s, &end);
        require(end == s.size() && std::isfinite(x), "invalid " + key);
        return x;
    }
    void finish() {
        if (!args.empty())
            throw std::runtime_error("unknown option " + args.begin()->first);
    }
    Config config() {
        Config c;
        c.vocab = number("--vocab", c.vocab);
        c.width = number("--width", c.width);
        c.context = number("--context", c.context);
        c.layers = number("--layers", c.layers);
        c.batch = number("--batch", c.batch);
        c.heads = number("--heads", c.heads);
        c.accum = number("--accum", 1);
        c.warmup = number("--warmup", 0);
        c.horizon = number("--cosine", 0);
        c.tied = number("--tied", 0);
        c.lr = real("--lr", c.lr);
        c.clip = real("--clip", c.clip);
        c.decay = real("--decay", c.decay);
        auto opt = get("--optimizer", "adamw");
        require(opt == "sgd" || opt == "adamw", "expected sgd or adamw");
        c.sgd = opt == "sgd";
        c.check();
        return c;
    }
};
void set_backend(const std::string &name) {
    if (name == "auto")
        return;
    if (name == "portable") {
        backend = Backend::portable;
        return;
    }
#ifdef __aarch64__
    if (name == "neon") {
        backend = Backend::neon;
        return;
    }
#endif
#ifdef __APPLE__
    if (name == "blas") {
        backend = Backend::blas;
        return;
    }
#endif
    throw std::runtime_error("unavailable backend " + name);
}
double peak_mb() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return usage.ru_maxrss / 1048576.;
#else
    return usage.ru_maxrss / 1024.;
#endif
}
void bench(Args &a) {
    auto c = a.config();
    int steps = a.number("--steps", 30);
    a.finish();
    require(steps > 0 && steps <= 10000, "invalid benchmark length");
    IDs ids(c.batch * c.context * 8 + 1);
    Random rng{7};
    for (auto &i : ids)
        i = rng.next() % c.vocab;
    BPE bpe;
    while (bpe.size() < c.vocab)
        bpe.append(0, 1);
    cout << "backend,parallel,steps,params,forward_ms,backward_ms,update_ms,tokens_s,peak_MiB,last_"
            "loss\n";
    for (auto name : std::vector<std::string>{
             "portable",
#ifdef __aarch64__
             "neon",
#endif
#ifdef __APPLE__
             "blas",
             "blas+gcd",
#endif
         }) {
        parallel = name == "blas+gcd";
        set_backend(parallel ? "blas" : name);
        Run run(c, bpe, 42, 0);
        for (int i = 0; i < 3; i++)
            run.train_step(ids);
        Timing p;
        auto start = Clock::now();
        float loss = 0;
        for (int i = 0; i < steps; i++)
            loss = run.train_step(ids, &p);
        double seconds = elapsed(start);
        cout << name << "," << parallel << "," << steps << "," << run.model.count() << ","
             << std::fixed << std::setprecision(4) << 1000 * p.forward / steps << ","
             << 1000 * p.backward / steps << "," << 1000 * p.update / steps << ","
             << double(steps) * c.batch * c.accum * c.context / seconds << "," << peak_mb() << ","
             << loss << std::endl;
    }
}
void describe(const Run &r) {
    auto c = r.model.c;
    std::string merges;
    for (auto [a, b] : r.bpe.merges) {
        merges += std::to_string(a) + "," + std::to_string(b) + "|";
    }

    cout << "{\"step\":" << r.step << ",\"params\":" << r.model.count() << ",\"width\":" << c.width
         << ",\"layers\":" << c.layers << ",\"heads\":" << c.heads << ",\"context\":" << c.context
         << ",\"batch\":" << c.batch << ",\"vocab\":" << c.vocab << ",\"lr\":" << c.lr
         << ",\"accum\":" << c.accum << ",\"warmup\":" << c.warmup << ",\"cosine\":" << c.horizon
         << ",\"tied\":" << c.tied << ",\"chunked\":" << c.chunked << ",\"tokenizer\":\""
         << std::hex << hash_bytes(merges) << std::dec << "\"" << ",\"hash\":\"" << std::hex
         << r.hash << std::dec << "\""
         << ",\"optimizer\":\"" << (c.sgd ? "SGD" : "AdamW") << "\",\"history\":[";
    bool first = true;
    for (auto m : r.history) {
        cout << (first ? "" : ",") << "[" << m.step << "," << m.train << "," << m.val << ","
             << m.tps << "," << m.grad << "," << m.rms << "," << m.rate << "," << m.forward_ms
             << "," << m.backward_ms << "," << m.update_ms << "," << m.peak_mb << "]";
        first = false;
    }
    cout << "]}\n";
}
std::string hex_bytes(const std::string &s) {
    std::ostringstream out;
    for (unsigned char c : s)
        out << std::hex << std::setfill('0') << std::setw(2) << int(c);
    return out.str();
}
void infer(Args &a, Run &r, bool json) {
    NoGrad guard;
    auto prompt = a.get("--prompt", "Alice was beginning to");
    if (prompt == "-")
        std::getline(std::cin, prompt, '\0');
    int n = a.number("--tokens", 80), k = a.number("--top-k", 30), seed = a.number("--seed", 42);
    int cached = a.number("--cache", 1);
    require(cached == 0 || cached == 1, "invalid cache setting");
    float temp = a.real("--temp", .8);
    int layer = a.number("--layer", 0), h = a.number("--head", 0);
    a.finish();
    auto &c = r.model.c;
    require(layer >= 0 && layer < c.layers && h >= 0 && h < c.heads && prompt.size() <= 65536,
            "invalid prompt, layer or head");
    require(temp >= 0 && temp <= 10 && k >= 0, "invalid sampling options");
    auto input = r.bpe.encode(prompt);
    auto output = generate(r.model, input, n, temp, k, {uint64_t(seed)}, cached);
    if (!json) {
        cout << r.bpe.decode(output) << "\n";
        return;
    }
    auto ctx = window(input, c.context);
    int t = int(ctx.size());
    Vec p;
    float rms;
    auto logits = r.model.forward(ctx, t, layer, &p, nullptr, &rms);
    cout << "{\"step\":" << r.step << ",\"completion\":\""
         << hex_bytes(r.bpe.decode(IDs(output.begin() + input.size(), output.end())))
         << "\",\"tokens\":[";
    for (int i = 0; i < t; i++)
        cout << (i ? "," : "") << "\"" << hex_bytes(r.bpe.pieces[ctx[i]]) << "\"";
    cout << "],\"attention\":[";
    for (int i = 0; i < t * t; i++)
        cout << (i ? "," : "") << p[h * t * t + i];
    cout << "],\"rms\":" << rms << ",\"ids\":[";
    for (int i = 0; i < t; i++)
        cout << (i ? "," : "") << ctx[i];
    cout << "],\"predictions\":[";
    // Full-softmax probabilities at temperature one, before sampler filtering.
    IDs order(c.vocab);
    std::iota(order.begin(), order.end(), 0);
    for (int i = 0; i < t; i++) {
        float *row = &logits->data[i * c.vocab];
        softmax(row, c.vocab);
        std::partial_sort(order.begin(), order.begin() + 8, order.end(),
                          [&](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
        cout << (i ? ",[" : "[");
        for (int j = 0; j < 8; j++) {
            int id = order[j];
            cout << (j ? ",[" : "[") << id << ",\"" << hex_bytes(r.bpe.pieces[id]) << "\","
                 << row[id] << "]";
        }
        cout << "]";
    }
    cout << "]}\n";
}
void train(Clock::time_point started, Run &r, const Data &data, const fs::path &path, int steps,
           int every) {
    auto &c = r.model.c;
    require(r.step + steps <= 100000000, "step limit exceeded");
    cout << "params=" << r.model.count() << " train_tokens=" << data.train.size()
         << " validation_tokens=" << data.val.size() << " vocab=" << c.vocab
         << " context=" << c.context << " batch=" << c.batch << "\n";
    Timing timing;
    int completed = 0;
    auto report = [&](float loss, float tps) {
        float val = evaluate(r.model, data.val);
        float ms = completed ? 1000.f / completed : 0;
        r.history.push_back({r.step, loss, val, tps, r.grad, r.rms, c.rate(r.step),
                             float(timing.forward * ms), float(timing.backward * ms),
                             float(timing.update * ms), float(peak_mb())});
        save(r, path);
        cout << "step=" << r.step << " train=" << loss << " val=" << val << " tok/s=" << tps
             << " grad=" << r.grad << std::endl;
    };
    if (!r.step)
        report(evaluate(r.model, data.train), 0);
    double sum = 0, seconds = 0;
    int count = 0;
    for (int i = 1; i <= steps; i++) {
        auto start = Clock::now();
        sum += r.train_step(data.train, &timing);
        seconds += elapsed(start);
        count++;
        completed++;
        if (r.step % every == 0 || i == steps || stopping) {
            report(sum / count, double(count) * c.context * c.batch * c.accum / seconds);
            count = 0;
            sum = 0;
            seconds = 0;
            if (stopping)
                break;
        }
    }
    double wall = elapsed(started);
    cout << "wall_s=" << wall
         << " end_to_end_tok_s=" << double(completed) * c.batch * c.context * c.accum / wall
         << "\n";
    cout << "mean_ms forward=" << timing.forward * 1000 / completed
         << " backward=" << timing.backward * 1000 / completed
         << " update=" << timing.update * 1000 / completed << " peak_MiB=" << peak_mb() << "\n";
}
int main(int argc, char **argv) try {
    auto started = Clock::now();
    std::string cmd = argc > 1 ? argv[1] : "help";
    if (cmd == "help" || cmd == "--help") {
        cout << "ink train|resume|eval|generate|inspect|probe|bench [--model run.ink] [--data "
                "data/alice.txt]\n"
             << "train/resume: --steps 1000 --every 25   train/bench: --width 64 --heads 4 "
                "--layers 2 --context 48 --batch 4 --vocab 512\n"
             << "--optimizer adamw|sgd --lr 0.002 --decay 0.01 --clip 1   train/generate: --seed "
                "42\n"
             << "generate/probe: --prompt TEXT --tokens 80 --temp 0.8 --top-k 30 --layer 0 --head "
                "0\n"
             << "train: --accum 1 --warmup 0 --cosine 0 --tied 0   inference: --cache 1\n"
             << "runtime: --backend auto|portable|neon|blas --parallel 0|1   bench: --steps 30\n";
        return 0;
    }
    Args a(argc, argv);
    if (cmd == "bench") {
        bench(a);
        return 0;
    }
    set_backend(a.get("--backend", "auto"));
    int workers = a.number("--parallel", cmd == "train" || cmd == "resume");
    require(workers == 0 || workers == 1, "--parallel expects 0 or 1");
    parallel = workers;
    auto file = a.get("--model", "run.ink");
    if (cmd == "generate" || cmd == "probe" || cmd == "inspect") {
        auto r = load(file);
        if (cmd == "inspect") {
            a.finish();
            describe(r);
        } else
            infer(a, r, cmd == "probe");
        return 0;
    }
    require(cmd == "train" || cmd == "resume" || cmd == "eval", "unknown command");
    auto text = read_file(a.get("--data", "data/alice.txt"), 64 << 20);
    if (cmd == "eval") {
        a.finish();
        auto r = load(file);
        require(hash_bytes(text) == r.hash, "corpus mismatch");
        Data data(text, r.bpe, r.model.c, false);
        float loss = evaluate(r.model, data.val, int(data.val.size()));
        cout << "validation_tokens="
             << (data.val.size() - 1) / r.model.c.context * r.model.c.context << " nats=" << loss
             << " perplexity=" << std::exp(loss) << "\n";
        return 0;
    }
    int steps = a.number("--steps", 1000), every = a.number("--every", 25);
    require(steps > 0 && steps <= 10000000 && every > 0, "invalid steps or reporting interval");
    std::signal(SIGINT, [](int) { stopping = 1; });
    WriterLock lock(file);
    if (cmd == "train") {
        require(!fs::exists(file), "checkpoint exists, use resume or another --model");
        auto c = a.config();
        int seed = a.number("--seed", 42);
        a.finish();
        BPE bpe;
        Data data(text, bpe, c, true);
        Run r(c, std::move(bpe), seed, data.hash);
        train(started, r, data, file, steps, every);
    } else {
        a.finish();
        auto r = load(file);
        require(hash_bytes(text) == r.hash, "corpus mismatch");
        Data data(text, r.bpe, r.model.c, false);
        train(started, r, data, file, steps, every);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "ink: " << e.what() << "\n";
    return 1;
}
