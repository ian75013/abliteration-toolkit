"""abliteration-toolkit -- a small, well-documented library for LLM abliteration.

Abliteration removes the *refusal* behaviour of a safety-tuned language model by
deleting a single direction from its residual stream -- no retraining required.
See ``docs/tutorial.pdf`` for the full explanation and the maths.

PUBLIC SURFACE
--------------
The **pure-math core** (``linalg``) is always importable, even without PyTorch,
because it is backend-agnostic (works on ``numpy`` and ``torch`` alike). It is
re-exported here directly:

    from abliteration import refusal_direction, ablate, orthogonalize_matrix

The **model-touching** pieces (capture activations, install hooks, orthogonalize
real weights, run the end-to-end pipeline, TransformerLens interop) require
``torch``/``transformers``. They are exposed via lazy attribute access so that
``import abliteration`` never pulls in PyTorch unless you actually use them:

    from abliteration import Abliterator       # triggers torch import on access

This keeps the math testable in a torch-free environment while still offering a
single, flat import namespace.
"""

from __future__ import annotations

from typing import Any

# Always-available, dependency-free numerical core.
from .linalg import (
    ablate,
    cosine_similarity,
    normalize,
    orthogonalize_matrix,
    project_onto,
    refusal_direction,
    vector_norm,
)

__version__ = "0.1.0"

# Names resolved lazily on first access -> module path to import them from.
# PEP 562 module __getattr__ lets us defer the heavy torch imports.
_LAZY: dict[str, str] = {
    "collect_last_token_activations": "abliteration.activations",
    "make_ablation_hook": "abliteration.hooks",
    "AblationContext": "abliteration.hooks",
    "iter_residual_modules": "abliteration.hooks",
    "orthogonalize_model": "abliteration.orthogonalize",
    "Abliterator": "abliteration.pipeline",
    "looks_like_refusal": "abliteration.pipeline",
    "apply_chat_template": "abliteration.data",
    "load_contrast_sets": "abliteration.data",
}

__all__ = [
    "ablate",
    "cosine_similarity",
    "normalize",
    "orthogonalize_matrix",
    "project_onto",
    "refusal_direction",
    "vector_norm",
    *_LAZY.keys(),
]


def __getattr__(name: str) -> Any:
    """Lazily import torch-dependent names on first access (PEP 562).

    Args:
        name: Attribute being accessed on the ``abliteration`` package.

    Returns:
        The requested object, imported from its defining submodule.

    Raises:
        AttributeError: If ``name`` is not a known public symbol.
    """
    module_path = _LAZY.get(name)
    if module_path is None:
        raise AttributeError(f"module 'abliteration' has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, name)
