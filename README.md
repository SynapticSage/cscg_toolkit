<img src="./assets/logo.png" width=40%>
<!--# Clone-Structured Cognitive Graph Toolkit-->

**Action-augmented cloned HMMs for higher-order sequence learning and cognitive map formation**

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Julia](https://img.shields.io/badge/julia-1.9+-blue.svg)](https://julialang.org)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org)

---

## Overview

This repository implements **Clone-Structured Cognitive Graphs (CSCG)**, a probabilistic framework for learning cognitive maps from sequential observations and actions. CSCGs build on **Cloned Hidden Markov Models (CHMM)**, which are sparse HMMs where each hidden state emits a single observation deterministically, with multiple "clones" per observation enabling context-dependent representations based on sequential context. CSCGs extend cloned HMMs by augmenting transitions with actions, enabling spatial/temporal/relational learning and vicarious evaluation (planning without execution) through message-passing inference.

Cognitive maps emerge naturally from latent higher-order sequence learning—organisms learn space by treating it as a sequence.

<p align="center"><img src="assets/cscg-map/cscg-map.gif" width="75%" alt="An agent walks a 6 by 8 room tiled with only four colours; the model sees only the colours and moves. As training goes on, a disc of 279 clones sheds unused clones and links up, through a tangle and a rough grid, into a clean 6 by 8 grid of 48 clones laid out like the room. A ring marks the clone the model decodes for the current step; on a new walk it never trained on, the ring moves in step with the agent."></p>

*From a stream of colours and moves alone, the clone graph learns the map of the room: 48 clones for 48 places, and the right place on all 400 steps of a new walk. One run, one seed; real EM snapshots and the model's real decoding at each, with frames between snapshots interpolated. [Full-size video](assets/cscg-map/cscg-map.webm) · [How it was made](assets/cscg-map/).*

---

## Repository Structure

```
cscg_toolkit/
├── README.md                    # This file
├── LICENSE                      # MIT License
├── julia/                       # Julia implementation (reference)
│   ├── Project.toml
│   ├── src/                     # Core CSCG library
│   ├── test/                    # Unit & integration tests
│   ├── scripts/                 # Example scripts
│   └── test_data/               # Test fixtures
├── jax/                         # JAX implementation (active development)
│   ├── chmm_jax/                # Core package
│   ├── tests/                   # Test suite
│   ├── examples/                # Usage examples
│   └── README.md                # JAX-specific docs
├── papers/                      # Reference papers and summaries
│   ├── pdf/                     # Original papers (PDFs)
│   ├── md/                      # Markdown conversions
│   └── summaries/               # Deep technical summaries with LaTeX
└── python/                      # Python reference implementation (legacy)
    ├── chmm_actions.py
    ├── intro.ipynb
    └── README.md
```

---

## Core Concepts

### What is a Cloned HMM?

A **Cloned Hidden Markov Model** is a sparse HMM where each hidden state emits a single observation deterministically. Multiple hidden states ("clones") can emit the same observation, enabling context-dependent representations:

```
Observations:  [x_0, x_1, x_2, ...]
                  ↓     ↓     ↓
Hidden States: [z_0,z_1,z_2] [z_3,z_4,z_5] [z_6,z_7,z_8] ...  (3 clones per observation)
```

**Key advantages**:
- **Context-dependent representations**: Same observation splits into different latent states based on sequential context
- **Variable-order dependencies**: Efficiently learns higher-order sequential structure without exponential state explosion
- **Computational efficiency**: Block-structured transitions exploit emission sparsity

### What is CSCG?

**Clone-Structured Cognitive Graphs** extend cloned HMMs by augmenting state transitions with actions. This enables:
- **Spatial/temporal learning**: Cognitive maps emerge from sequential experience with actions
- **Vicarious evaluation**: Message-passing inference enables planning without execution
- **Flexible structure**: Learns graphs from severely aliased observations (same visual input at multiple locations)

### Algorithm Summary

The Baum-Welch algorithm takes a simpler form for cloned HMMs due to emission sparsity:

1. **Forward pass**:

$$\alpha(n+1)^\top = \alpha(n)^\top \, T(x_n, a_n, x_{n+1})$$

   Computes $\alpha(n) = P(x_{1:n}, a_{1:n-1}, z_n)$ using only $M \times M$ blocks.

2. **Backward pass**:

$$\beta(n) = T(x_n, a_n, x_{n+1}) \, \beta(n+1)$$

   Computes $\beta(n) = P(x_{n+1:N}, a_{n:N-1} \mid z_n)$ using only $M \times M$ blocks.

3. **E-step**:

$$\xi_{ikj}(n) = \frac{\alpha(n) \circ T(i, a_n, j) \circ \beta(n+1)^\top}{\alpha(n)^\top \, T(i, a_n, j) \, \beta(n+1)}$$

   Expected transition counts from clone-set $i$ via action $k$ to clone-set $j$.

4. **M-step**:

$$T(i, k, j) = \frac{\sum_n \xi_{ikj}(n)}{\sum_{k', j', n} \xi_{ik'j'}(n)}$$

   Normalize expected counts to probability distributions.

**Key insight**: Only compute blocks $T(x_n, a_n, x_{n+1})$ appearing in the observed sequence, yielding $O(M^2 |\Sigma|^2 T N_a)$ complexity instead of $O((M|\Sigma|)^2 T N_a)$ for a standard HMM.

**Alternatives**:
- **Viterbi training**: Hard assignment ($\arg\max$) instead of soft expectations for faster convergence
- **Pseudocount smoothing**: Add $\kappa > 0$ to all counts for regularization and to prevent zero probabilities
- **Gradient descent** (future): Planned enhancement for end-to-end integration with neural networks

---

## Installation

This repository contains multiple implementations with different strengths:

- **JAX** (active development): Differentiable CHMM with PyTorch integration, `vmap` batching, and soft-observation interface for end-to-end neural hybrid training. Slower than Numba for pure EM, but supports `jax.grad`, GPU, and gradient flow through observation weights to upstream encoders. See [jax/README.md](jax/README.md)
- **Julia** (reference): Original research implementation with comprehensive test fixtures. See [julia/README.md](julia/README.md)
- **Python/Numba** (fast EM): Numba `@njit`-compiled forward/backward/EM -- fastest option for pure discrete EM on CPU, but no autodiff or neural integration. See [python/README.md](python/README.md)

---

## Component Maturity

| Component | Status | Notes |
|-----------|--------|-------|
| JAX core (message passing, EM) | **Stable** | Forward/backward/E-step tested against dense reference oracles |
| Batched inference (vmap) | **Stable** | 10-50x speedup via `jax.vmap`, heterogeneous clones supported |
| Soft-observation interface | **Stable** | `forward_backward_soft` + batched `forward_soft_batch` (27.8x vmap speedup); encoder gradients verified |
| PyTorch bridge | **Stable** | `TorchCHMM` with `forward_soft_batch()` for end-to-end differentiable hybrid models; transitions default to sphere coordinates (`parameterization="sqrt"`, Lázaro-Gredilla et al. 2026), `"softmax"` optional |
| Navigation experiments | **In progress** | George et al. 2021 severe aliasing: EM gives each of the 48 cells its own clone, 100% disambiguation (280 clones, 10,000 steps, 500 iterations, one seed). The 16.7% reported earlier was a Viterbi backtrace bug, not a training failure |
| Julia implementation | **Reference** | Original research implementation, all tests passing |
| Python/Numba implementation | **Fast EM** | Fastest for pure discrete EM on CPU; no autodiff or neural integration |

## Contributing

This is a research project. Contributions are welcome!

**Priority areas**:
- [x] Soft-observation CHMM interface (`forward_backward_soft`, batched via vmap)
- [x] PyTorch bridge with end-to-end encoder gradient flow
- [x] Navigation experiment: reach the paper's 100% disambiguation with EM
- [ ] Viterbi refinement for clone sharpening after EM
- [ ] Sequential tasks (language modeling, sequential MNIST)
- [ ] GPU benchmarks vs Numba CPU baseline

**Workflow**:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass (`julia --project=julia test/runtests.jl`)
5. Submit a pull request

---

## References

This implementation is based on the following research:

### Foundational Papers

- Dedieu, A., Gothoskar, N., Swingle, S., Lehrach, W., Lázaro-Gredilla, M., & George, D. (2019). Learning higher-order sequential structure with cloned HMMs. *arXiv:1905.00507*
   - Provides theoretical convergence guarantees, demonstrates 10% improvement over LSTMs on language modeling
- George, D., Rikhye, R.V., Gothoskar, N., Guntupalli, J.S., Dedieu, A., & Lázaro-Gredilla, M. (2021). Clone-structured graph representations enable flexible learning and vicarious evaluation of cognitive maps. *Nature Communications, 12*(1), 2392
   - Extends CHMMs with actions, explains hippocampal splitter cells, route encoding, remapping phenomena
- Raju, R.V., Guntupalli, J.S., Zhou, G., Lázaro-Gredilla, M., & George, D. (2022). Space is a latent sequence: Structured sequence learning as a unified theory of representation in the hippocampus. *arXiv:2212.01508* (published *Science Advances*, 2024)
   - Explains dozen+ hippocampal phenomena with single mechanism: latent higher-order sequence learning
- Kansky, K., et al. (2017). Schema networks: Zero-shot transfer with a generative causal model of intuitive physics. *arXiv:1706.04317*
- Lázaro-Gredilla, M., et al. (2018). Beyond imitation: Zero-shot task transfer on robots by learning concepts as cognitive programs. *arXiv:1812.02788* (*Science Robotics*)

### Methods Used in This Toolkit

- Lázaro-Gredilla, M., Miconi, T., Zheng, A., Sun, W., & George, D. (2026). Latent Credit Assignment: Gradient Descent on the Sphere Learns Plannable Cognitive Maps under Strong Aliasing. *Astera Institute*. [thestacks.org](https://thestacks.org/publications/gradient-descent-on-the-sphere-learns-cognitive-maps-under-strong-aliasing-01m88e4b9eg2g6mvyj5n4b22vr)
   - Source of the square-root ("sphere") coordinates behind `TorchCHMM`'s default `parameterization="sqrt"`: each column of T is `u**2 / ||u||**2` with `||u|| = 2`, which makes plain gradient steps natural-gradient steps and lets small, correct transitions grow under aliasing, where softmax stalls. Our implementation is independent of their released code.

### Technical Summaries

Comprehensive paper summaries available in:
- **Synthesis**: [`papers/summaries/README.md`](papers/summaries/README.md) - Cross-paper evolution and unified framework
- **Neuroscience**: [`papers/summaries/00_neuroscience_connections.md`](papers/summaries/00_neuroscience_connections.md) - Hippocampal phenomena explained (place cells, remapping, splitter cells)
- **Individual papers**: [`papers/summaries/`](papers/summaries/) - Deep dive into each paper's methods and results

---

## License

MIT License - see [LICENSE](LICENSE) for details

---

*Last updated: 2025-11-02*
