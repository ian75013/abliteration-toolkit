"""Permanent weight orthogonalization for a HuggingFace decoder model.

WHY
---
Once a refusal direction has been chosen, the production-grade way to abliterate
is to bake the change into the weights, so the modified model is a normal
checkpoint you can save and share -- no runtime hooks required.

The principle (from ``linalg.orthogonalize_matrix``): for every weight matrix
that *writes into the residual stream*, remove any component that points along
the refusal direction ``r̂``::

    W_orth = W - r̂ (r̂ᵀ W)

After this, no part of the network can add to ``r̂`` anywhere, so the model
cannot reconstruct the refusal feature downstream.

WHICH WEIGHTS WRITE TO THE STREAM (Llama/Mistral/Qwen family)
-------------------------------------------------------------
* the token **embedding** matrix (``embed_tokens.weight``),
* each block's **attention output projection** (``self_attn.o_proj.weight``),
* each block's **MLP down/output projection** (``mlp.down_proj.weight``).

HuggingFace stores ``nn.Linear`` weights as ``[out_features, in_features]``.
For ``o_proj`` and ``down_proj`` the *output* feature axis is ``d_model`` (axis
0), which is the residual dimension -- so we orthogonalize columns indexed by
axis 1, i.e. we apply :func:`orthogonalize_matrix` directly. The embedding
matrix is ``[vocab, d_model]`` so its residual axis is axis 1 and we transpose
around the call. Both cases are handled below.
"""

from __future__ import annotations

from typing import Any

from .linalg import normalize, orthogonalize_matrix


def _set_weight(param: Any, new_value: Any) -> None:
    """Copy a freshly computed matrix into a parameter in place, dtype-safe.

    We copy into the existing tensor (rather than reassigning) so the parameter
    keeps its device, dtype and autograd registration. The new value is cast
    back to the parameter's dtype because the orthogonalization math is done in
    a higher precision for numerical safety.

    Args:
        param: The ``torch.nn.Parameter`` to overwrite.
        new_value: The replacement tensor (any compatible dtype/device).
    """
    param.data.copy_(new_value.to(param.dtype).to(param.device))


def orthogonalize_model(model: Any, direction: Any) -> Any:
    """Orthogonalize every residual-writing weight of ``model`` against a direction.

    Mutates the model in place and also returns it for convenience. The
    direction is normalised first. All math is carried out in float32 for
    numerical stability, then cast back to each parameter's native dtype.

    Args:
        model: A loaded HuggingFace causal-LM (Llama/Mistral/Qwen-style).
        direction: Refusal direction ``[d_model]`` (``torch.Tensor``). Should be
            taken from the layer chosen during evaluation; the *same* direction
            is removed from all weights.

    Returns:
        The same ``model`` instance, now abliterated.

    Raises:
        AttributeError: If the model does not expose the expected Llama-style
            attribute layout. Extend the attribute paths for other families.

    Example:
        >>> # orthogonalize_model(model, r_hat)
        >>> # model.save_pretrained("my-abliterated-model")
    """
    import torch

    unit = normalize(direction.float())

    def ortho(weight_2d: Any, residual_axis: int) -> Any:
        """Orthogonalize a 2-D weight whose residual axis is ``residual_axis``."""
        w = weight_2d.float()
        if residual_axis == 0:
            return orthogonalize_matrix(w, unit)
        # residual axis is 1 -> work on the transpose, then transpose back.
        return orthogonalize_matrix(w.T, unit).T

    with torch.no_grad():
        # 1) Token embeddings: [vocab, d_model] -> residual axis = 1.
        embed = model.get_input_embeddings()
        _set_weight(embed.weight, ortho(embed.weight, residual_axis=1))

        # 2) Per-block attention and MLP output projections: [d_model, *] axis 0.
        for block in _decoder_blocks(model):
            o_proj = block.self_attn.o_proj
            _set_weight(o_proj.weight, ortho(o_proj.weight, residual_axis=0))

            down_proj = block.mlp.down_proj
            _set_weight(down_proj.weight, ortho(down_proj.weight, residual_axis=0))

    return model


def _decoder_blocks(model: Any) -> list[Any]:
    """Return the list of decoder blocks for a Llama-style model.

    Args:
        model: A loaded HuggingFace causal-LM.

    Returns:
        The ``model.model.layers`` module list.

    Raises:
        AttributeError: If the layout is not Llama-style.
    """
    try:
        return list(model.model.layers)
    except AttributeError as exc:
        raise AttributeError(
            "orthogonalize_model expects a Llama-style layout "
            "(model.model.layers, block.self_attn.o_proj, block.mlp.down_proj). "
            "Adapt _decoder_blocks() and orthogonalize_model() for this architecture."
        ) from exc
