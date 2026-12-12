# Engine and laboratory architecture

The CLI owns training, evaluation, inference and persistence. The Python server owns local experiment selection and process lifetime. The browser never implements the numerical model.

```mermaid
flowchart LR
    U[Browser] -->|local JSON| S[Python server]
    S -->|fixed argument list| C[C++ CLI]
    S -->|manifest and events| R[Run directory]
    C --> D[Corpus split and BPE]
    D --> M[Decoder and graph]
    M --> O[Backward and optimizer]
    O -->|write then rename| K[Checkpoint]
    K -->|inspect, resume or probe| C
    C -->|metrics and predictions| S
    K --- R
```

## Forward and reverse paths

```mermaid
flowchart TD
    E[Token plus position embeddings] --> X[Residual stream]
    X --> N[LayerNorm]
    N --> Q[Packed Q K V]
    Q --> A[Causal multi-head attention]
    A --> O[Output projection]
    X --> R[Add]
    O --> R
    R --> L[LayerNorm]
    L --> F[Expand 4x, GELU, contract]
    R --> Z[Add]
    F --> Z
    Z -->|next block| X
    Z -->|last block| H[Final norm and vocabulary projection]
    H --> C[Mean cross-entropy]
    C --> B[Reverse topological traversal]
    B --> G[Accumulate, clip once, update]
```

**Tensor core.** [tensor.hpp](../src/tensor.hpp) stores row-major FP32 matrices. Operators record parent pointers and local derivatives. Backward seeds the scalar root, visits each node once and adds edge contributions. A conventional call clears gradients. Accumulation retains leaf gradients only and clears intermediates. Do not mutate inputs before backward, share a mutable model across threads or change global backend flags during execution. Only first derivatives are supported.

```cpp
#include "tensor.hpp"
int main() {
    auto x = ink::tensor(1, 1);
    x->data[0] = 3;
    auto y = ink::matmul(x, x);
    ink::backward(ink::add(y, y));
    return x->grad[0] == 12 ? 0 : 1;
}
```

**Decoder.** [model.hpp](../src/model.hpp) flattens batch and time to [B×T,D]. The packed projection is [B×T,3D]. Each head owns one disjoint slice per sequence. Only key positions up to the query index enter the row softmax. The pullback computes p × (g − dot(p,g)) and accumulates Q, K and V derivatives. Projection layers have no bias. LayerNorm uses ε = 1e−5. GELU uses the tanh approximation. There is no dropout. Optional weight tying projects through the transpose of the token table and accumulates both gradient paths into one leaf. Shared embeddings receive no weight decay.

**Inference.** A local cache stores K and V in each layer after prefill. While there is room, one new query attends to all retained keys. Storage is approximately 2 × layers × T × D × 4 bytes. At overflow the previous positions all change. Ink recomputes the last T positions and resets indices to zero to preserve the original model's semantics. This limits speedups for long completions. The cache belongs to one sequence and one immutable model. Probes compute complete prompt attention independently of cached generation.

**Training.** [run.hpp](../src/run.hpp) samples uniform windows with replacement. Each target is the next token. For A equal-sized microbatches, each backward pass seeds 1/A. Gradients accumulate over all A, are clipped once by global L2 norm and then applied by SGD or AdamW. AdamW uses β₁ = 0.9, β₂ = 0.999, ε = 1e−8 and bias correction. Decay applies only to projection matrices. The optional linear warmup reaches peak at step W. Cosine interpolation reaches 10% of peak at absolute step H and stays there. The counter advances on optimizer updates.

**Data.** Split at 90% of the bytes, moving back to a UTF-8 boundary. Fit ranked BPE merges on at most the first 256 KiB of training data, breaking frequency ties by smaller pair ID. All 256 byte IDs are reserved. Encoding uses repeated replacement through 256 merges and a ranked priority queue beyond that. New runs encode each partition in 1 MiB pieces, preventing merges across those boundaries. This trades a small change in token boundaries for bounded encoding scratch space. Legacy runs retain whole-split encoding. The CLI reads the file into memory and retains both ID streams. It is not an out-of-core loader.

**Memory.** The default parameter arrays occupy about 16 bytes per scalar including gradients and two moments. Checkpoint serialization needs a further 12 bytes per parameter plus metadata. Each block saves B × heads × T² attention probabilities. Accumulation releases each microbatch graph before the next pass. The 4 GiB estimate covers a single model's core arrays. Corpus buffers, Python, OS allocations and parallel jobs are outside the estimate. Even inference currently loads optimizer buffers.

## Checkpoints and concurrency

The little-endian archive contains a magic/version, individually encoded numeric configuration fields, ranked token pairs, update index, batch RNG state, corpus fingerprint, history and registered parameter arrays in order. Each weight array is immediately followed by first and second moments. Version 2 adds accumulation, schedule, tying and encoding mode plus extended history fields. Its reader supplies defaults for version 1. Validation checks bounds, history ordering, finite values, nonnegative second moments, exact byte consumption and an FNV-1a checksum. FNV is an accidental-corruption check. The separate manifest carries a SHA-256 dataset digest.

The CLI takes an advisory writer lock on a stable sibling file. A save creates a unique temporary file, writes and closes it, then renames it over the prior checkpoint. Readers can open complete generations during training. There is no fsync-based durability guarantee. SIGINT requests a final report at an update boundary. A hard crash may lose work after the preceding report.

[server.py](../web/server.py) serializes run changes, excludes concurrent training and CPU benchmarks, and bounds simultaneous probes. Training is a subprocess. The page polls the latest atomic report. Inspection of large checkpoints is throttled because it still reads all parameters. Browser tabs share the active experiment. A stale action carrying the old experiment ID is rejected. Snapshot copies are read-only in the UI. The server is intended for one trusted local user.
