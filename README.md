# nexus_simple

**`nexus_simple`** is a lightweight, **local-LLM-first** O(1)-VRAM dynamic memory, hybrid retrieval, and giant-context processing library built for local inference engines (`llama.cpp` / `llama-server`, LM Studio, Ollama, vLLM, Qwen, Ternary Bonsai).

Nexus connects local models with persistent, searchable memory while keeping resource use practical.

- **Author:** `r3ze` (`r3ze.projects`)
- **Repository:** https://github.com/R3zeProjects/nexus (branch `nexus-simple`)
- **Security & Advisories:** https://github.com/R3zeProjects/nexus/security/advisories/new
- **Version:** `0.6.8`
- **License:** Dual-licensed (`>= v0.3.1`: `PolyForm-Noncommercial-1.0.0` for personal/noncommercial open source OR paid Commercial License via `COMMERCIAL-LICENSE.md`; `<= v0.3.0`: MIT)

Release history and every behavioural change live in [CHANGELOG.md](CHANGELOG.md). API stability tiers (Stable / Beta / Experimental) are defined in [docs/STABILITY.md](docs/STABILITY.md) and enforced by `scripts/check_stability_coverage.py`.

---

## Installation

Clone the repository and import directly from the root, or install in editable mode:

```bash
git clone --branch nexus-simple --single-branch https://github.com/R3zeProjects/nexus.git nexus-simple
cd nexus-simple
pip install -e .
# Optional extras:
pip install -e ".[fast]"   # numpy acceleration
pip install -e ".[faiss]"  # faiss vector backend
pip install -e ".[st]"     # sentence-transformers embedder
pip install -e ".[research]"  # torch/scipy/scikit-learn for packed and BPCN runtimes
