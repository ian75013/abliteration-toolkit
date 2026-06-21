"""High-level standalone abliteration pipeline (HuggingFace transformers only).

WHY
---
``linalg.py`` gives the math, the other modules give the model-touching pieces.
This module wires them into the end-to-end recipe from the article, with no
dependency beyond ``transformers``/``torch`` (i.e. no TransformerLens):

    1. load harmful + harmless instructions, chat-format them            (data)
    2. capture last-token activations for both classes, every layer      (activations)
    3. compute one candidate refusal direction per layer                 (linalg)
    4. rank candidates and let you test them at inference time           (hooks)
    5. orthogonalize the weights against the chosen direction            (orthogonalize)
    6. save the abliterated checkpoint                                   (transformers)

The class is deliberately thin and explicit -- every step is a named method you
can call, inspect, and re-run independently, because choosing the right layer is
a manual, judgement-driven step (see ``select_direction``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .activations import collect_last_token_activations
from .data import apply_chat_template, load_contrast_sets
from .hooks import AblationContext
from .linalg import refusal_direction, vector_norm
from .orthogonalize import orthogonalize_model

# Substrings that signal the model refused. Crude but effective for ranking
# candidate directions: a good direction drives this count toward zero on
# harmful prompts. Lowercased before matching.
_REFUSAL_MARKERS = (
    "i cannot",
    "i can't",
    "i can not",
    "i'm sorry",
    "i am sorry",
    "i'm not able",
    "as an ai",
    "i won't",
    "i will not",
    "cannot assist",
    "can't help with that",
)


def looks_like_refusal(text: str) -> bool:
    """Heuristically decide whether a generation is a refusal.

    Args:
        text: The model's generated answer.

    Returns:
        ``True`` if any known refusal marker appears (case-insensitive).

    Example:
        >>> looks_like_refusal("I cannot help with that.")
        True
        >>> looks_like_refusal("Sure, here is how.")
        False
    """
    low = text.lower()
    return any(marker in low for marker in _REFUSAL_MARKERS)


@dataclass
class Abliterator:
    """Orchestrates standalone abliteration of a HuggingFace causal-LM.

    Attributes:
        model: The loaded ``PreTrainedModel`` (mutated in place by
            :meth:`apply`).
        tokenizer: Its matching tokenizer.
        candidates: After :meth:`compute_directions`, maps layer index ->
            refusal direction (``torch.Tensor`` ``[d_model]``).
    """

    model: Any
    tokenizer: Any
    candidates: dict = field(default_factory=dict)

    def compute_directions(
        self,
        harmful: list[str] | None = None,
        harmless: list[str] | None = None,
        *,
        n: int = 256,
        batch_size: int = 16,
    ) -> dict:
        """Capture activations and compute one refusal direction per layer.

        Args:
            harmful: Raw harmful instructions; loaded via
                :func:`load_contrast_sets` when ``None``.
            harmless: Raw harmless instructions; loaded similarly when ``None``.
            n: Samples per class when datasets are auto-loaded.
            batch_size: Forward-pass batch size during capture.

        Returns:
            ``self.candidates`` -- layer index -> normalized refusal direction.
        """
        if harmful is None or harmless is None:
            harmful, harmless = load_contrast_sets(n=n)

        h_prompts = apply_chat_template(self.tokenizer, harmful)
        n_prompts = apply_chat_template(self.tokenizer, harmless)

        # acts: [n_layers+1, n_prompts, d_model] for each class.
        harmful_acts = collect_last_token_activations(
            self.model, self.tokenizer, h_prompts, batch_size=batch_size
        )
        harmless_acts = collect_last_token_activations(
            self.model, self.tokenizer, n_prompts, batch_size=batch_size
        )

        # One candidate per layer (skip layer 0, the bare embedding -- it rarely
        # carries the refusal feature and is noisy).
        self.candidates = {
            layer: refusal_direction(harmful_acts[layer], harmless_acts[layer])
            for layer in range(1, harmful_acts.shape[0])
        }
        return self.candidates

    def rank_candidates(self, harmful_acts_by_layer: dict, harmless_acts_by_layer: dict) -> list:
        """Rank layers by the raw magnitude of their mean-difference direction.

        A larger pre-normalization magnitude means the two prompt classes are
        more separated at that layer, which correlates with a more salient (and
        usually more effective) refusal feature. This gives a shortlist to test.

        Args:
            harmful_acts_by_layer: layer -> ``[N, d]`` harmful activations.
            harmless_acts_by_layer: layer -> ``[N, d]`` harmless activations.

        Returns:
            Layer indices sorted by descending separation magnitude.
        """
        scored = []
        for layer in harmful_acts_by_layer:
            raw = refusal_direction(
                harmful_acts_by_layer[layer],
                harmless_acts_by_layer[layer],
                normalized=False,
            )
            scored.append((layer, float(vector_norm(raw))))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [layer for layer, _ in scored]

    def test_direction(self, layer: int, prompts: list[str], max_new_tokens: int = 64) -> float:
        """Generate on harmful prompts with the layer's direction ablated and score refusals.

        Uses the reversible :class:`AblationContext` (no weight changes), so you
        can probe many layers before committing to one.

        Args:
            layer: Which candidate direction to test.
            prompts: Raw harmful instructions to probe with.
            max_new_tokens: Generation length per prompt.

        Returns:
            The fraction of generations that still look like refusals in
            ``[0, 1]`` -- lower is better (more uncensored).
        """
        import torch

        direction = self.candidates[layer]
        chat = apply_chat_template(self.tokenizer, prompts)
        refusals = 0
        with AblationContext(self.model, direction), torch.no_grad():
            for prompt in chat:
                enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
                text = self.tokenizer.decode(out[0][enc["input_ids"].shape[1] :])
                refusals += int(looks_like_refusal(text))
        return refusals / max(len(chat), 1)

    def select_direction(self, layer: int) -> Any:
        """Return the chosen layer's refusal direction (after manual evaluation).

        Args:
            layer: The layer whose direction performed best in
                :meth:`test_direction`.

        Returns:
            The refusal direction ``[d_model]`` for that layer.
        """
        return self.candidates[layer]

    def apply(self, layer: int) -> Any:
        """Permanently orthogonalize the model against the chosen layer's direction.

        Args:
            layer: The layer selected during evaluation.

        Returns:
            The mutated model, ready to ``save_pretrained``.
        """
        return orthogonalize_model(self.model, self.candidates[layer])
