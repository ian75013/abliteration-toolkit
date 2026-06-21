"""Inference-time abliteration via forward hooks (no weight changes).

WHY
---
There are two ways to remove the refusal direction (see ``linalg.py`` and
``orthogonalize.py``):

1. **Permanently**, by editing the weights -- irreversible, ships in the model.
2. **At inference time**, by intercepting activations as they flow through the
   network and subtracting the refusal component on the fly. This is what this
   module does.

The inference-time route is the right tool while you are still *experimenting*:
you can switch the intervention on and off, try a different layer's direction,
or compare ablated vs. original generations -- all without ever mutating the
model. The classic recipe (Arditi et al.) installs the same projection hook on
**every** transformer block so the refusal direction is suppressed everywhere
in the residual stream, at every token position.

This module imports ``torch`` lazily (inside functions / on first use) so that
the pure-math core in ``linalg.py`` -- and its tests -- keep working in
environments without PyTorch installed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .linalg import ablate, normalize


def make_ablation_hook(direction: Any) -> Callable[..., Any]:
    """Build a PyTorch forward hook that ablates ``direction`` from a module's output.

    The returned callable matches the signature expected by
    ``torch.nn.Module.register_forward_hook``. It transparently handles modules
    that return either a bare tensor (e.g. an embedding) or a tuple whose first
    element is the hidden-state tensor (the common HuggingFace decoder-block
    convention, where the rest of the tuple is attention/cache state).

    The direction is normalised once, here, so the hook itself stays cheap.

    Args:
        direction: The refusal direction, a 1-D ``torch.Tensor`` of shape
            ``[d_model]`` living on the same device/dtype as the activations.

    Returns:
        A hook ``fn(module, inputs, output) -> output`` that returns the output
        with its ``direction`` component projected out of the last axis.

    Example:
        >>> # handle = block.register_forward_hook(make_ablation_hook(r_hat))
        >>> # ... run model.generate(...) ...
        >>> # handle.remove()  # restores original behaviour
    """
    unit = normalize(direction)

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        """Subtract the refusal component from the hidden states.

        Args:
            _module: The module being hooked (unused).
            _inputs: The module inputs (unused).
            output: The module output -- a tensor or a tuple ``(hidden, *rest)``.

        Returns:
            The output with ``unit`` ablated from the hidden states; the tuple
            structure (if any) is preserved.
        """
        if isinstance(output, tuple):
            hidden = output[0]
            return (ablate(hidden, unit), *output[1:])
        return ablate(output, unit)

    return hook


def iter_residual_modules(model: Any) -> list[Any]:
    """Return the per-block modules whose outputs feed the residual stream.

    Different HuggingFace architectures name the decoder block list differently
    (``model.model.layers`` for Llama/Mistral/Qwen, ``transformer.h`` for
    GPT-2/Falcon). We probe the common locations so the caller does not have to.

    Args:
        model: A loaded HuggingFace ``PreTrainedModel``.

    Returns:
        A list of ``torch.nn.Module`` decoder blocks, in order.

    Raises:
        AttributeError: If no known block-list attribute is found.
    """
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj: Any = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return list(obj)
        except AttributeError:
            continue
    raise AttributeError(
        "Could not locate the decoder block list on this model. "
        "Pass the blocks explicitly, or extend iter_residual_modules() with the "
        "attribute path for this architecture."
    )


class AblationContext:
    """Context manager that ablates a direction for the duration of a ``with`` block.

    This is the ergonomic, reversible way to *test* a direction: install hooks
    on every block, generate, then have the hooks removed automatically on exit
    -- even if an exception is raised. The model's weights are never touched.

    Args:
        model: A loaded HuggingFace ``PreTrainedModel``.
        direction: Refusal direction ``[d_model]`` (``torch.Tensor``).
        blocks: Optional explicit list of modules to hook; defaults to every
            decoder block discovered by :func:`iter_residual_modules`.

    Example:
        >>> # with AblationContext(model, r_hat):
        >>> #     out = model.generate(**inputs)   # refusal suppressed here
        >>> # # hooks removed; model back to normal
    """

    def __init__(self, model: Any, direction: Any, blocks: list[Any] | None = None) -> None:
        self._model = model
        self._hook = make_ablation_hook(direction)
        self._blocks = blocks if blocks is not None else iter_residual_modules(model)
        self._handles: list[Any] = []

    def __enter__(self) -> AblationContext:
        """Register the ablation hook on every target block."""
        self._handles = [b.register_forward_hook(self._hook) for b in self._blocks]
        return self

    def __exit__(self, *_exc: object) -> bool:
        """Remove every registered hook, restoring the original forward pass."""
        for handle in self._handles:
            handle.remove()
        self._handles = []
        return False  # never suppress exceptions
