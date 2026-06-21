"""Capture residual-stream activations from a HuggingFace model.

WHY
---
To estimate the refusal direction we need, for each prompt, the hidden state at
the **last token position** of every layer. HuggingFace already exposes exactly
that when you pass ``output_hidden_states=True``: the model returns a tuple of
``n_layers + 1`` tensors (the embedding output plus one per block), each shaped
``[batch, seq, d_model]``. We slice the last token and stack across prompts.

We deliberately use this public API rather than manual hooks for the *capture*
step: it is architecture-agnostic, batched, and needs no knowledge of internal
module names. (Manual hooks are still used for the *intervention* step in
``hooks.py``, where we must modify the stream in place.)

``torch`` and ``transformers`` are imported lazily so importing the package
costs nothing in a torch-free environment.
"""

from __future__ import annotations

from typing import Any


def _require_torch() -> Any:
    """Import torch on demand with a clear, actionable error if it is missing.

    Returns:
        The imported ``torch`` module.

    Raises:
        ImportError: If PyTorch is not installed, with install guidance.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError(
            "PyTorch is required for activation capture. Install the project's "
            "model extras: `pip install -r requirements.txt` (or "
            "`pip install torch transformers`)."
        ) from exc
    return torch


def collect_last_token_activations(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    batch_size: int = 16,
    device: str | None = None,
) -> Any:
    """Run prompts through the model and return last-token hidden states per layer.

    Args:
        model: A loaded HuggingFace ``PreTrainedModel`` (already on ``device``).
        tokenizer: Its matching tokenizer. The prompts are expected to be
            already formatted with the chat template (see ``data.py``).
        prompts: List of prompt strings to run.
        batch_size: How many prompts to process per forward pass. Kept small by
            default because activations for *every* layer are retained and that
            dominates VRAM; lower it further on small GPUs.
        device: Device to move inputs to; defaults to the model's own device.

    Returns:
        A ``torch.Tensor`` of shape ``[n_layers + 1, n_prompts, d_model]`` -- the
        last-token residual-stream activation of every prompt at every layer
        (index 0 is the embedding output, index ``L`` is the output of block
        ``L-1``). Indexing ``acts[layer]`` gives the ``[n_prompts, d_model]``
        matrix you feed to :func:`abliteration.linalg.refusal_direction`.

    Example:
        >>> # acts = collect_last_token_activations(model, tok, harmful_prompts)
        >>> # harmful_layer8 = acts[8]            # [n_prompts, d_model]
    """
    torch = _require_torch()
    if device is None:
        device = str(next(model.parameters()).device)

    per_layer_chunks: list[Any] = []  # one [n_layers+1, chunk, d_model] per batch

    model.eval()
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
            out = model(**enc, output_hidden_states=True)

            # hidden_states: tuple of (n_layers+1) tensors [batch, seq, d_model].
            # The "last token" is the last NON-PADDING token of each sequence, so
            # we use the attention mask to find it rather than blindly taking -1
            # (which would be a pad token under right-padding).
            mask = enc["attention_mask"]  # [batch, seq]
            last_idx = mask.sum(dim=1) - 1  # [batch] index of final real token
            rows = torch.arange(mask.shape[0], device=device)

            # Gather last-token state from every layer -> [n_layers+1, batch, d].
            stacked = torch.stack(
                [hs[rows, last_idx, :].float().cpu() for hs in out.hidden_states],
                dim=0,
            )
            per_layer_chunks.append(stacked)

            del out, enc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Concatenate batches along the prompt axis -> [n_layers+1, n_prompts, d].
    return torch.cat(per_layer_chunks, dim=1)
