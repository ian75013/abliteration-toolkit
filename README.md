# abliteration-toolkit

A small, **heavily-documented** library and tutorial for **abliteration** — the
technique that removes the *refusal* behaviour of a safety-tuned language model
by deleting a single direction from its residual stream, **without any
retraining**.

This repository has two halves:

1. **A tutorial** — [`docs/tutorial.pdf`](docs/tutorial.pdf) (source:
   [`docs/tutorial.tex`](docs/tutorial.tex)) — a generic, from-first-principles
   explanation of how abliteration works, with all the maths.
2. **A library** — [`src/abliteration/`](src/abliteration/) — a clean,
   executable implementation you can read alongside the tutorial and run on a
   real model.

Both are derived from Maxime Labonne's article
[*Uncensor any LLM with abliteration*](https://huggingface.co/blog/mlabonne/abliteration),
which itself builds on Arditi et al. (2024), *Refusal in LLMs is mediated by a
single direction*. The library's design mirrors FailSpy's reference
implementation [`FailSpy/abliterator`](https://github.com/FailSpy/abliterator).

> ⚠️ **Ethics & scope.** Abliteration disables safety guardrails. This toolkit
> exists for **research, red-teaming, interpretability, and education** — to
> *understand* how refusal is represented and how fragile it is. You are
> responsible for what you do with a model you abliterate. See
> [Ethics](#ethics) below.

---

## The idea in 30 seconds

A safety-tuned model decides to refuse using **one direction** `r` in its
residual stream (the `d_model`-dimensional vector that flows through the
network). Abliteration:

1. **Finds `r`** as the difference of mean activations on *harmful* vs.
   *harmless* prompts:  `r = mean(harmful) − mean(harmless)`, then normalises it.
2. **Removes `r`** either
   - *at inference time*, by projecting it out of activations with hooks
     (`a − (a·r̂) r̂`), reversible and great for experimentation; or
   - *permanently*, by orthogonalising every weight that writes to the stream
     (`W − r̂ r̂ᵀ W`), producing a normal checkpoint you can save and share.

That's the whole technique. The tutorial derives each step; the library
implements them.

## Repository layout

```
src/abliteration/
  linalg.py                  backend-agnostic math core (numpy AND torch) — the heart
  activations.py             capture last-token residual activations from a HF model
  hooks.py                   inference-time ablation via forward hooks (reversible)
  orthogonalize.py           permanent weight orthogonalization (HF Llama-style)
  data.py                    load + chat-format harmful/harmless instruction sets
  pipeline.py                high-level `Abliterator` orchestrator (standalone)
  transformerlens_interop.py optional TransformerLens backend (mirrors the article)
tests/                       numpy-only unit tests — run with no model, no network
examples/abliterate_llama.py end-to-end script on a real model
docs/tutorial.tex|pdf        the generic tutorial
```

## Two backends

| Backend | Module | Dependencies | When to use |
|---|---|---|---|
| **Standalone** | `pipeline.py`, `hooks.py`, `orthogonalize.py` | `transformers`, `torch` | Default. Works on any HF causal-LM, no heavy interpretability stack. |
| **TransformerLens** | `transformerlens_interop.py` | `transformer-lens` | Reproduce the original article exactly; target named `resid_pre/mid/post` points; interop with `abliterator`-style workflows. |

The **maths is identical** across both — `transformerlens_interop` reuses
`linalg`, so there is a single source of truth for every formula.

## Install

```bash
# Just the tests / reading the code (no torch, fast):
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .

# To abliterate a REAL model (large download):
pip install -r requirements.txt          # adds torch, transformers, datasets
# Optional original-article backend:
pip install transformer-lens
```

## Run the tests

The numerical core is backend-agnostic, so the **entire suite runs on numpy
alone** — no PyTorch, no model download, no network:

```bash
pytest                      # 13 unit tests + 8 docstring examples
ruff check src/ tests/
```

## Library quickstart

The pure-math core works on plain numpy arrays — you can verify every formula
interactively:

```python
import numpy as np
from abliteration import refusal_direction, ablate, orthogonalize_matrix

harmful  = np.random.randn(256, 4096)   # last-token activations, harmful prompts
harmless = np.random.randn(256, 4096)   # ... harmless prompts

r = refusal_direction(harmful, harmless)   # unit vector [4096]
a_clean = ablate(harmful[0], r)            # one activation, refusal removed
assert abs(a_clean @ r) < 1e-5             # now orthogonal to the refusal dir
```

End-to-end on a real model (needs `requirements.txt`):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from abliteration import Abliterator

tok = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B-Instruct", torch_dtype=torch.bfloat16, device_map="auto")

abl = Abliterator(model, tok)
abl.compute_directions()             # 1 candidate direction per layer
abl.test_direction(layer=13, prompts=[...])   # reversible probe, returns refusal rate
abl.apply(layer=13)                  # permanently orthogonalize the weights
model.save_pretrained("my-abliterated-model")
```

or just run [`examples/abliterate_llama.py`](examples/abliterate_llama.py).

## Build the tutorial PDF

```bash
cd docs && latexmk -pdf tutorial.tex     # or: pdflatex tutorial.tex (twice)
```

## A note on quality recovery (DPO "healing")

Abliteration can dent benchmark scores (MMLU/ARC) because the orthogonalisation
is a blunt edit. The article recovers most of the loss with a light round of
**DPO** fine-tuning (e.g. `mlabonne/orpo-dpo-mix-40k`). That step is described
in the tutorial but intentionally **out of scope** for this library, which
focuses on the abliteration mechanism itself.

## Ethics

Abliteration removes refusals; it does not add capabilities. Legitimate uses
include safety research, interpretability, red-teaming, removing over-broad
refusals for benign tasks, and education. Do not use it to produce content that
is illegal or that harms people. The maintainers provide this as a study of how
refusal is represented in transformers — handle the resulting models
responsibly.

## References

- M. Labonne, *Uncensor any LLM with abliteration* — https://huggingface.co/blog/mlabonne/abliteration
- A. Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, 2024 — https://arxiv.org/abs/2406.11717
- FailSpy, *abliterator* — https://github.com/FailSpy/abliterator
- N. Nanda et al., *TransformerLens* — https://github.com/TransformerLensOrg/TransformerLens

## License

MIT — see [LICENSE](LICENSE).
