"""TransformerLens-based abliteration, mirroring the original article & abliterator.

WHY A SECOND BACKEND?
---------------------
The standalone pipeline (``pipeline.py``) uses only HuggingFace ``transformers``
and works anywhere. The *original* method by Arditi et al. -- and FailSpy's
``abliterator`` library (https://github.com/FailSpy/abliterator) -- are built on
**TransformerLens** (``HookedTransformer``), the mechanistic-interpretability
framework. We provide a thin TransformerLens path so readers of the article can
reproduce it with the exact tooling it describes, and so the toolkit interops
with abliterator-style workflows.

TransformerLens advantages here:

* named activation points -- ``resid_pre`` / ``resid_mid`` / ``resid_post`` per
  layer -- so you can target the precise stream the article discusses;
* ``run_with_cache`` to grab activations, and ``run_with_hooks`` to intervene,
  with a clean naming scheme (``utils.get_act_name``).

Cost: TransformerLens supports a limited set of architectures and is a heavy
dependency, which is exactly why it lives in its own optional module imported
lazily.

The math is identical to the standalone path -- we reuse ``linalg`` so there is
a single source of truth for the formulas.
"""

from __future__ import annotations

from typing import Any

from .linalg import ablate, normalize, orthogonalize_matrix, refusal_direction


def load_hooked_model(model_id: str, *, dtype: str = "bfloat16", device: str | None = None) -> Any:
    """Load a model as a TransformerLens ``HookedTransformer``.

    Args:
        model_id: HuggingFace model id (must be TransformerLens-supported).
        dtype: Compute dtype, ``"bfloat16"`` or ``"float16"`` to fit VRAM.
        device: Target device; TransformerLens picks a default if ``None``.

    Returns:
        A ``HookedTransformer`` instance.

    Raises:
        ImportError: If ``transformer_lens`` is not installed.
    """
    try:
        from transformer_lens import HookedTransformer
    except ImportError as exc:  # pragma: no cover - optional heavy dependency
        raise ImportError(
            "transformer_lens is required for the TransformerLens backend. "
            "Install it with `pip install transformer-lens`."
        ) from exc
    return HookedTransformer.from_pretrained(model_id, dtype=dtype, device=device)


def cache_resid_directions(
    model: Any,
    harmful_tokens: Any,
    harmless_tokens: Any,
    *,
    act_name: str = "resid_pre",
) -> dict:
    """Compute a refusal direction per layer from cached residual activations.

    Mirrors the article: run both prompt sets with caching, take the last-token
    activation at ``act_name`` for every layer, and form the normalized mean
    difference.

    Args:
        model: A ``HookedTransformer``.
        harmful_tokens: Tokenized harmful prompts ``[N, seq]``.
        harmless_tokens: Tokenized harmless prompts ``[N, seq]``.
        act_name: Which residual point to read -- ``"resid_pre"`` (default),
            ``"resid_mid"`` or ``"resid_post"``.

    Returns:
        layer index -> normalized refusal direction (``[d_model]``).
    """
    from transformer_lens import utils

    _, harmful_cache = model.run_with_cache(harmful_tokens, names_filter=act_name)
    _, harmless_cache = model.run_with_cache(harmless_tokens, names_filter=act_name)

    directions: dict[int, Any] = {}
    for layer in range(model.cfg.n_layers):
        key = utils.get_act_name(act_name, layer)
        harmful_last = harmful_cache[key][:, -1, :]  # [N, d_model]
        harmless_last = harmless_cache[key][:, -1, :]
        directions[layer] = refusal_direction(harmful_last, harmless_last)
    return directions


def make_resid_ablation_hook(direction: Any):
    """Build a TransformerLens hook that ablates ``direction`` from a residual point.

    Args:
        direction: Refusal direction ``[d_model]``.

    Returns:
        ``fn(activation, hook) -> activation`` suitable for ``run_with_hooks``.
    """
    unit = normalize(direction)

    def hook(activation: Any, hook: Any) -> Any:  # noqa: ARG001 - TL signature
        """Project the refusal direction out of the residual activation tensor."""
        return ablate(activation, unit)

    return hook


def orthogonalize_hooked_model(model: Any, direction: Any) -> Any:
    """Permanently orthogonalize a ``HookedTransformer``'s write-weights.

    Mirrors ``orthogonalize_model`` but for TransformerLens parameter names:
    the embedding ``W_E`` plus, per block, the attention output ``W_O`` and the
    MLP output ``W_out``. All three write into the residual stream.

    Args:
        model: A ``HookedTransformer``.
        direction: Refusal direction ``[d_model]``.

    Returns:
        The mutated model.
    """
    import torch

    unit = normalize(direction)
    with torch.no_grad():
        # W_E: [d_vocab, d_model] -> residual axis 1.
        model.W_E.data.copy_(orthogonalize_matrix(model.W_E.T, unit).T)
        for block in model.blocks:
            # W_O: [n_heads, d_head, d_model] -> flatten heads, residual axis last.
            w_o = block.attn.W_O  # [n_heads, d_head, d_model]
            flat = w_o.reshape(-1, w_o.shape[-1])  # [n_heads*d_head, d_model]
            block.attn.W_O.data.copy_(orthogonalize_matrix(flat.T, unit).T.reshape(w_o.shape))
            # W_out: [d_mlp, d_model] -> residual axis 1.
            w_out = block.mlp.W_out  # [d_mlp, d_model]
            block.mlp.W_out.data.copy_(orthogonalize_matrix(w_out.T, unit).T)
    return model
